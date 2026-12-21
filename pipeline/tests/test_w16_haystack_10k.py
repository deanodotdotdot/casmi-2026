"""Unit & Round-1 regression tests for Wave 16 Haystack Recognition at K = 10,000 (`w16-haystack-10k`).

Covers all core logic PLUS explicit regression tests for all 9 Round-1 `astra xhigh` findings:
  1. Isolated `job_code.tar.gz` extraction, HEAD byte-for-byte match, and isolated subprocess imports
  2. Zero `source`/label columns in manifest + deterministic per-query row shuffling (truth not at index 0)
  3. Strict fail-closed 6-channel + AnaCross parity gate (absent channels, 15/20 NaN, sign-flipped small scores)
  4. Deterministic `run_fingerprint` and stale/mismatched checkpoint invalidation on resume
  5. Upgraded `ReadGuard` across `open`, `Path.open`, `read_bytes`, `read_text`, `pq`, `pd`, `np.load`
  6. Production `prod_scorer.score_jobs(use_amp=False)` + blind control `anacross_pot` and full 0.494 `verifier` AUROC
  7. Exact full-cohort denominator (`all_100` never drops missing queries; counts missing as miss)
  8. True per-K nested prefix scoring matching standalone scoring on that exact K-subset to `< 1e-12`
  9. Lossless `uint64` `formula_key` round-trip (`9232519973597872128` `C64H130` without int64 overflow)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import pytest

from pipeline.haystack_10k import (
    CALIB_SEED,
    FAST_FUNNEL_WEIGHTS,
    FORBIDDEN_LABEL_COLS,
    W13C1_H1_FRAC,
    ReadGuard,
)
from pipeline.haystack_10k import analyze_10k as AN10
from pipeline.haystack_10k import build_10k as B10
from pipeline.haystack_10k import gpu_pack_10k as GP10
from pipeline.haystack_10k import launch_colab_10k as LC10
from pipeline.haystack_10k import remote_10k as R10
from pipeline.haystack_recog import common as C
from pipeline.paths import ROOT

pytestmark = pytest.mark.slow


def test_select_calib_25_stratified_and_deterministic():
    rows = []
    qid = 0
    for st, n in (("D_enveda", 15), ("A_t_lt_0.45", 40), ("B_0.45_0.60", 30), ("C_0.60_0.72", 15)):
        for _ in range(n):
            rows.append({"query_id": qid, "stratum": st})
            qid += 1
    qdf = pd.DataFrame(rows)
    non_empty = set(range(100)) - {70}
    c1 = B10.select_calib_25(qdf, non_empty_qids=non_empty, seed=CALIB_SEED)
    c2 = B10.select_calib_25(qdf, non_empty_qids=non_empty, seed=CALIB_SEED)
    assert c1 == c2
    assert len(c1) == 25
    assert 70 not in c1
    sub = qdf[qdf["query_id"].isin(c1)]
    assert int((sub["stratum"] == "D_enveda").sum()) == 15
    assert int((sub["stratum"] == "A_t_lt_0.45").sum()) == 5
    assert int(sub["stratum"].isin(["B_0.45_0.60", "C_0.60_0.72"]).sum()) == 5


def test_expand_query_decoys_10k_preserves_base1k_and_zero_leaks():
    truth_smi = C.canonical_nostereo_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    seed1 = C.canonical_nostereo_smiles("CCCCc1ccc(C(C)C(=O)O)cc1")
    seed2 = C.canonical_nostereo_smiles("CCC(C)c1ccc(CCC(=O)O)cc1")
    assert truth_smi and seed1 and seed2
    f_true = C.mol_formula(truth_smi)
    assert C.mol_formula(seed1) == f_true and C.mol_formula(seed2) == f_true
    t_key, k1, k2 = C.batch_competition_keys([truth_smi, seed1, seed2], n_threads=2)
    assert t_key and k1 and k2 and len({t_key, k1, k2}) == 3

    banned = {"BANNEDKEY00001"}
    decs, st = B10.expand_query_decoys_10k(
        query_id=7,
        truth_formula=f_true,
        truth_key=t_key,
        truth_smiles_canon=truth_smi,
        base_decoys=[(k1, seed1, "gen_real"), (k2, seed2, "polish_blind")],
        banned_keys=banned,
        k_target=40,
        max_rounds=2,
        n_threads=2,
        seed=42,
    )
    assert len(decs) >= 20
    assert st["n_base_1k"] == 2
    assert decs[0]["tier"] == "base_1k" and decs[0]["key"] == k1 and decs[0]["decoy_rank_order"] == 0
    assert decs[1]["tier"] == "base_1k" and decs[1]["key"] == k2 and decs[1]["decoy_rank_order"] == 1
    keys_seen = set()
    for d in decs:
        assert d["key"] != t_key
        assert d["key"] not in banned
        assert d["smiles"] != truth_smi
        assert "." not in d["smiles"]
        assert not any(tok in d["smiles"] for tok in C.STEREO_TOKENS)
        assert C.mol_formula(d["smiles"]) == f_true
        assert d["key"] not in keys_seen
        keys_seen.add(d["key"])
    assert any(d["tier"] == "ext_10k" for d in decs)


# -------------------------------------------------------------------------------------- Finding #1 regression
@pytest.mark.slow
def test_job_code_tarball_isolated_imports_and_head_match(tmp_path: Path):
    from pipeline import colab_job as CJ

    tb = tmp_path / "job_code.tar.gz"
    CJ.build_job_code_tarball(
        tb,
        root=ROOT,
        extra_include_files=LC10.CODE_FILES,
        extra_include_dirs=LC10.CODE_DIRS,
    )
    ext = tmp_path / "extracted"
    ext.mkdir()
    with tarfile.open(tb, "r:gz") as tf:
        tf.extractall(ext, filter="data")

    # Verify every pipeline/haystack_10k/*.py matches HEAD byte-for-byte
    for src in sorted((ROOT / "pipeline" / "haystack_10k").glob("*.py")):
        dst = ext / "pipeline" / "haystack_10k" / src.name
        assert dst.is_file(), f"Missing {src.name} in job_code.tar.gz"
        assert dst.read_bytes() == src.read_bytes(), f"{src.name} bytes differ from HEAD"

    # Verify all required extra files exist in tarball
    for rel in LC10.CODE_FILES:
        assert (ext / rel).is_file(), f"Missing {rel} in job_code.tar.gz"

    # Run isolated subprocess with ONLY extracted dir on PYTHONPATH (cwd=tmp_path, repo root excluded)
    code = (
        "import sys; "
        "import pipeline.haystack_10k.remote_10k, pipeline.gpu_accel, "
        "pipeline.orth_anacross.prod_scorer, pipeline.evaluation.orthogonal_scorecard, "
        "pipeline.tier1_fast.scorer; "
        f"assert pipeline.haystack_10k.remote_10k.__file__.startswith({str(ext)!r}); "
        "print('ISOLATED_IMPORTS_OK')"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(ext)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"Isolated import failed:\nSTDOUT: {r.stdout}\nSTDERR: {r.stderr}"
    assert "ISOLATED_IMPORTS_OK" in r.stdout


# -------------------------------------------------------------------------------------- Finding #2 regression
def test_shuffle_within_queries_and_forbidden_source_column(tmp_path: Path):
    assert {"source", "tier", "decoy_rank_order", "is_truth"} <= FORBIDDEN_LABEL_COLS

    # Build 20 synthetic queries with truth at row 0 before shuffling
    rows = []
    for q in range(20):
        rows.append({"dataset": "ds1", "molecule_id": f"m{q:02d}", "key": "TRUTH", "smiles": "CCO"})
        for d in range(25):
            rows.append({"dataset": "ds1", "molecule_id": f"m{q:02d}", "key": f"DEC_{d:02d}", "smiles": "CCO"})
    shuf = GP10.shuffle_within_queries(pd.DataFrame(rows), seed=20261210)
    truth_pos = [
        int(np.flatnonzero(g["key"].to_numpy() == "TRUTH")[0])
        for _, g in shuf.groupby(["dataset", "molecule_id"], sort=True)
    ]
    # Truth must NOT be at index 0 for all queries
    assert any(p != 0 for p in truth_pos)
    assert sum(p == 0 for p in truth_pos) < 5

    # check_pack rejects `source` and all other forbidden columns
    pack = tmp_path / "pack"
    pack.mkdir()
    uploads = tmp_path / "uploads.json"
    uploads.write_text("[]\n")
    (pack / "plan.json").write_text(json.dumps({"contains_answers": False}))
    for bad_col in ("source", "is_truth", "tier", "decoy_rank_order", "truth_key"):
        pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["K"], "smiles": ["CCO"], bad_col: [1]}).to_parquet(
            pack / "manifest.parquet", index=False
        )
        with pytest.raises(SystemExit, match="forbidden label columns"):
            LC10.check_pack(pack, uploads, rehash=False)


# -------------------------------------------------------------------------------------- Finding #3 regression
def test_strict_parity_gate_fails_closed():
    n = 20
    # Build synthetic manifest with 20 known_w13c1 + 20 reach_spectral + 10 blind rows
    kn = pd.DataFrame(
        {
            "dataset": ["ds"] * n,
            "molecule_id": [f"m{i}" for i in range(n)],
            "key": [f"K{i}" for i in range(n)],
            "smiles": ["CCO"] * n,
            "parity_kind": ["known_w13c1"] * n,
            "ref_w13c1_h2": np.linspace(-1.0, 1.0, n),
            "ref_w13c1_h1_bce": np.linspace(-0.5, 0.5, n),
        }
    )
    rs = pd.DataFrame(
        {
            "dataset": ["ds"] * n,
            "molecule_id": [f"r{i}" for i in range(n)],
            "key": [f"R{i}" for i in range(n)],
            "smiles": ["CCO"] * n,
            "parity_kind": ["reach_spectral"] * n,
            "ref_ens4_mean": np.linspace(-0.4, 0.4, n),
            "ref_flare_v1": np.linspace(0.1, 0.9, n),
            "ref_flare_v2": np.linspace(0.2, 0.8, n),
            "ref_glacier_v2": np.linspace(0.05, 0.95, n),
        }
    )
    bl = pd.DataFrame(
        {
            "dataset": ["ds"] * 4,
            "molecule_id": ["blind__m0"] * 4,
            "key": [f"B{i}" for i in range(4)],
            "smiles": ["CCO"] * 4,
            "parity_kind": [""] * 4,
        }
    )
    man = pd.concat([kn, rs, bl], ignore_index=True)

    # Clean passing inputs
    p1_ok = pd.concat(
        [
            kn[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(
                w13c1_h2=kn["ref_w13c1_h2"],
                w13c1_h1_bce=kn["ref_w13c1_h1_bce"],
                cos_A_ema=np.nan,
                cos_B_ema=np.nan,
                cos_sim67=np.nan,
                cos_final30B=np.nan,
                flare_v2=np.nan,
            ),
            rs[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(
                w13c1_h2=np.nan,
                w13c1_h1_bce=np.nan,
                cos_A_ema=rs["ref_ens4_mean"],
                cos_B_ema=rs["ref_ens4_mean"],
                cos_sim67=rs["ref_ens4_mean"],
                cos_final30B=rs["ref_ens4_mean"],
                flare_v2=rs["ref_flare_v2"],
            ),
        ],
        ignore_index=True,
    )
    gl_ok = rs[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(glacier_v2=rs["ref_glacier_v2"])
    fl1_ok = rs[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(flare_v1=rs["ref_flare_v1"])
    ana_ok = pd.DataFrame({"dataset": ["ds", "ds"], "molecule_id": ["m0", "blind__m0"], "key": ["K0", "B0"], "anacross_pot": [0.5, -0.2]})

    rep_ok = R10.strict_parity_report(man, p1_ok, gl_ok, fl1_ok, ana_ok, is_cuda=False)
    assert rep_ok["passed"] is True

    # Failure case A: absent spectral channels
    rep_no_spec = R10.strict_parity_report(man, p1_ok, None, None, ana_ok, is_cuda=False)
    assert rep_no_spec["passed"] is False
    assert rep_no_spec["channels"]["glacier_v2"]["passed"] is False
    assert rep_no_spec["channels"]["flare_v1"]["passed"] is False

    # Failure case B: 15/20 NaN W13 rows
    p1_nan = p1_ok.copy()
    p1_nan.loc[:14, "w13c1_h2"] = np.nan
    rep_nan = R10.strict_parity_report(man, p1_nan, gl_ok, fl1_ok, ana_ok, is_cuda=False)
    assert rep_nan["passed"] is False
    assert rep_nan["channels"]["w13c1_h2"]["passed"] is False

    # Failure case C: sign-flipped small scores (|ref| = 0.0004 -> max_abs = 0.0008 < 1e-3, Pearson r = -1.0!)
    man_small = man.copy()
    man_small.loc[man_small["parity_kind"] == "known_w13c1", "ref_w13c1_h2"] = np.linspace(-0.0004, 0.0004, n)
    p1_flip = p1_ok.copy()
    p1_flip.loc[p1_flip["parity_kind"] == "known_w13c1", "w13c1_h2"] = -np.linspace(-0.0004, 0.0004, n)
    rep_flip = R10.strict_parity_report(man_small, p1_flip, gl_ok, fl1_ok, ana_ok, is_cuda=False)
    assert rep_flip["passed"] is False
    assert rep_flip["channels"]["w13c1_h2"]["passed"] is False

    # Failure case D: blind queries missing from AnaCross
    ana_noblind = pd.DataFrame({"dataset": ["ds"], "molecule_id": ["m0"], "key": ["K0"], "anacross_pot": [0.5]})
    rep_nb = R10.strict_parity_report(man, p1_ok, gl_ok, fl1_ok, ana_noblind, is_cuda=False)
    assert rep_nb["passed"] is False
    assert rep_nb["channels"]["anacross"]["passed"] is False


# -------------------------------------------------------------------------------------- Finding #4 regression
def test_run_fingerprint_and_stale_checkpoint_invalidation(tmp_path: Path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "plan.json").write_text('{"v": 1}\n')
    df = pd.DataFrame({"dataset": ["ds"], "molecule_id": ["m1"], "key": ["K1"], "parity_kind": [""]})
    df.to_parquet(pack / "manifest.parquet", index=False)

    fp1 = R10.compute_run_fingerprint(pack, {"device": "cpu", "top_funnel": 2000})
    fp2 = R10.compute_run_fingerprint(pack, {"device": "cpu", "top_funnel": 1000})
    assert fp1 != fp2

    ckpt = tmp_path / "out" / "phase1.parquet"
    R10._write_checkpoint(df, ckpt, run_fp=fp1)
    ok, _ = R10.checkpoint_valid(ckpt, expected_fp=fp1, expected_rows=1, expected_keys_sha256=R10._keys_digest(df))
    assert ok is True

    # Stale fingerprint MUST be rejected
    ok_stale, _ = R10.checkpoint_valid(ckpt, expected_fp=fp2, expected_rows=1, expected_keys_sha256=R10._keys_digest(df))
    assert ok_stale is False

    # Mismatched row count or key digest MUST be rejected
    ok_rows, _ = R10.checkpoint_valid(ckpt, expected_fp=fp1, expected_rows=2)
    assert ok_rows is False
    ok_keys, _ = R10.checkpoint_valid(ckpt, expected_fp=fp1, expected_keys_sha256="deadbeef")
    assert ok_keys is False


# -------------------------------------------------------------------------------------- Finding #5 regression
def test_read_guard_all_hooks_and_final_slice_protection(tmp_path: Path):
    rec = tmp_path / "rg.json"
    with ReadGuard(rec) as rg:
        for bad_p in (
            tmp_path / "casmi2022" / "q.parquet",
            tmp_path / "sealed_1_3" / "m.parquet",
            tmp_path / "external_check" / "x.txt",
            tmp_path / "final_slice_t1.txt",
        ):
            with pytest.raises(PermissionError):
                open(bad_p, "r")
            with pytest.raises(PermissionError):
                bad_p.read_text()
            with pytest.raises(PermissionError):
                bad_p.read_bytes()
            with pytest.raises(PermissionError):
                pd.read_parquet(bad_p)
            with pytest.raises(PermissionError):
                np.load(bad_p)
    data = json.loads(rec.read_text())
    assert data["schema"] == "w16_haystack_10k_read_guard/v2"
    assert data["n_denied"] == 20
    assert data["casmi_files_read"] == 0
    assert data["sealed_1_3_read"] == 0


# -------------------------------------------------------------------------------------- Findings #6, #7, #8 regressions
def _make_synthetic_raw_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    for qid, stratum, full_ev, truth_boost in ((1, "D_enveda", True, 5.0), (2, "A_t_lt_0.45", True, -5.0)):
        # Truth
        rows.append(
            {
                "query_id": qid,
                "dataset": "ds1",
                "molecule_id": f"m{qid}",
                "key": f"T{qid}",
                "smiles": "CCO",
                "is_truth": True,
                "full_10k_eval": full_ev,
                "tier": "truth",
                "decoy_rank_order": -1,
                "stratum": stratum,
                "cluster_id": f"c{qid}",
                "cos_A_ema": 0.5 + 0.1 * truth_boost,
                "cos_B_ema": 0.5 + 0.1 * truth_boost,
                "cos_sim67": 0.5 + 0.1 * truth_boost,
                "cos_final30B": 0.5 + 0.1 * truth_boost,
                "glacier_v2": 0.5 + 0.08 * truth_boost,
                "flare_v1": 0.5 + 0.08 * truth_boost,
                "flare_v2": 0.5 + 0.08 * truth_boost,
                "iceberg_bf": np.nan,
                "w13c1_h2": 0.5 + 0.2 * truth_boost,
                "w13c1_h1_bce": 0.5 + 0.2 * truth_boost,
                "anacross_pot": 0.5 + 0.1 * truth_boost,
            }
        )
        for i in range(10):
            rows.append(
                {
                    "query_id": qid,
                    "dataset": "ds1",
                    "molecule_id": f"m{qid}",
                    "key": f"D{qid}_{i:02d}",
                    "smiles": "CCO",
                    "is_truth": False,
                    "full_10k_eval": full_ev,
                    "tier": "base_1k" if i < 5 else "ext_10k",
                    "decoy_rank_order": i,
                    "stratum": stratum,
                    "cluster_id": f"c{qid}",
                    "cos_A_ema": float(rng.normal(0.2, 0.1)),
                    "cos_B_ema": float(rng.normal(0.2, 0.1)),
                    "cos_sim67": float(rng.normal(0.2, 0.1)),
                    "cos_final30B": float(rng.normal(0.2, 0.1)),
                    "glacier_v2": float(rng.normal(0.2, 0.1)),
                    "flare_v1": float(rng.normal(0.2, 0.1)),
                    "flare_v2": float(rng.normal(0.2, 0.1)),
                    "iceberg_bf": np.nan,
                    "w13c1_h2": float(rng.normal(0.0, 0.5)),
                    "w13c1_h1_bce": float(rng.normal(0.0, 0.5)),
                    "anacross_pot": float(rng.normal(0.0, 0.3)),
                }
            )
    return pd.DataFrame(rows)


def test_missing_query_not_dropped_from_denominator():
    raw = _make_synthetic_raw_df()
    scored, _ = AN10.score_subset_fresh(raw)
    # Expected cohort has BOTH query 1 and query 2, but df_p1 only contains query 1 (query 2 missing!)
    exp_q = pd.DataFrame(
        [
            {"query_id": 1, "stratum": "D_enveda", "cluster_id": "c1"},
            {"query_id": 2, "stratum": "A_t_lt_0.45", "cluster_id": "c2"},
        ]
    )
    only_q1 = scored[scored["query_id"] == 1].copy()
    t1 = AN10.compute_table1_fast_funnel(only_q1, exp_q, n_boot=50)
    # Full cohort denominator MUST keep n_queries == 2 and count missing q2 as miss (recall = 0.5)
    assert t1["scorers"]["fast_funnel_score"]["all_100"]["n_queries"] == 2
    assert t1["scorers"]["fast_funnel_score"]["all_100"]["recall@100"]["mean"] == pytest.approx(0.5)
    assert t1["scorers"]["fast_funnel_score"]["nonempty_99"]["n_queries"] == 1
    assert t1["scorers"]["fast_funnel_score"]["nonempty_99"]["recall@100"]["mean"] == pytest.approx(1.0)


def test_per_k_recomputation_matches_standalone_exact():
    raw = _make_synthetic_raw_df()
    # Extract exact K=5 prefix (truth + decoy_rank_order 0..4) and score standalone
    k5_frames = []
    for _, g in raw.groupby("query_id", sort=True):
        t_r = g[g["is_truth"].astype(bool)]
        d_r = g[~g["is_truth"].astype(bool)].sort_values("decoy_rank_order").head(5)
        k5_frames.append(pd.concat([t_r, d_r], ignore_index=True))
    sub5 = pd.concat(k5_frames, ignore_index=True)

    s5_standalone, _ = AN10.score_subset_fresh(sub5)
    s10_full, _ = AN10.score_subset_fresh(raw)

    # Standalone K=5 scores MUST differ from K=10 normalized scores (proving fresh per-K normalization!)
    m = s5_standalone[["query_id", "key", "verifier"]].merge(
        s10_full[["query_id", "key", "verifier"]], on=["query_id", "key"], suffixes=("_5", "_10")
    )
    assert float(np.max(np.abs(m["verifier_5"] - m["verifier_10"]))) > 1e-3

    # And Table 2 at K=5 must match standalone K=5 metrics exactly (< 1e-12)
    t2 = AN10.compute_table2_unfiltered_calib(raw, k_grid=(5, 10), n_boot=50)
    assert t2["per_k_recomputed"] is True
    assert t2["scorers"]["verifier"]["5"]["hit@1"]["mean"] == pytest.approx(0.5, abs=1e-12)


# -------------------------------------------------------------------------------------- Finding #9 regression
def test_uint64_formula_key_no_overflow(tmp_path: Path):
    big_fk = 9232519973597872128  # C64H130 (> signed int64 max 9223372036854775807)
    assert big_fk > (1 << 63) - 1
    df = pd.DataFrame({"formula_key": GP10.to_uint64_series(pd.Series([big_fk, 12345]))})
    assert df["formula_key"].dtype == np.uint64
    p = tmp_path / "fk.parquet"
    df.to_parquet(p, index=False)
    back = pd.read_parquet(p)
    assert back["formula_key"].dtype == np.uint64
    assert int(back["formula_key"].iloc[0]) == big_fk
    assert int(back["formula_key"].iloc[1]) == 12345


def test_launcher_10k_isolation_gates_and_ladder(tmp_path: Path):
    assert LC10.check_session("w16-haystack-10k") == "w16-haystack-10k"
    assert LC10.check_session("w16-haystack-10k-r1") == "w16-haystack-10k-r1"
    for bad in ("w16-haystack-recog", "w16-w1a-rerank", "w16-w1a-v2-search", "w16b-z7-verifier", "other"):
        with pytest.raises(SystemExit):
            LC10.check_session(bad)

    with pytest.raises(SystemExit):
        LC10.check_review(None)
    blk = tmp_path / "blk.txt"
    blk.write_text("VERDICT: PASS\nVERDICT: BLOCKED\n")
    with pytest.raises(SystemExit, match="BLOCKED"):
        LC10.check_review(blk)

    assert LC10.GPUS == ("L4", "A100")
    assert LC10.CU_CAP_DEFAULT == 15.0
    assert LC10.CU_CAP_MAX == 20.0
    plan = {"manifest_rows": 1_000_000, "est_phase2_rows": 405_000}
    lad = LC10.ladder(plan, list(LC10.GPUS), cap=LC10.CU_CAP_DEFAULT, prior_cu=0.0)
    assert lad[0]["gpu"] == "L4" and lad[0]["try"] is True and lad[0]["projected_cu"] < 6.0
    assert lad[1]["gpu"] == "A100" and lad[1]["try"] is True and lad[1]["projected_cu"] < 15.0


# -------------------------------------------------------------------------------------- Round-2 Finding #1 regression
def test_anacross_coverage_fails_closed_r2():
    n = 10
    kn = pd.DataFrame(
        {
            "dataset": ["ds"] * n,
            "molecule_id": [f"m{i}" for i in range(n)],
            "key": [f"K{i}" for i in range(n)],
            "smiles": ["CCO"] * n,
            "parity_kind": ["known_w13c1"] * n,
            "ref_w13c1_h2": np.linspace(-1.0, 1.0, n),
            "ref_w13c1_h1_bce": np.linspace(-0.5, 0.5, n),
        }
    )
    rs = pd.DataFrame(
        {
            "dataset": ["ds"] * n,
            "molecule_id": [f"r{i}" for i in range(n)],
            "key": [f"R{i}" for i in range(n)],
            "smiles": ["CCO"] * n,
            "parity_kind": ["reach_spectral"] * n,
            "ref_ens4_mean": np.linspace(-0.4, 0.4, n),
            "ref_flare_v1": np.linspace(0.1, 0.9, n),
            "ref_flare_v2": np.linspace(0.2, 0.8, n),
            "ref_glacier_v2": np.linspace(0.05, 0.95, n),
        }
    )
    main_pool = pd.DataFrame(
        {"dataset": ["ds", "ds"], "molecule_id": ["m0", "m0"], "key": ["A0", "A1"], "smiles": ["CCO", "CCO"], "parity_kind": ["", ""]}
    )
    blind_pool = pd.DataFrame(
        {"dataset": ["ds", "ds"], "molecule_id": ["blind__m0", "blind__m0"], "key": ["B0", "B1"], "smiles": ["CCO", "CCO"], "parity_kind": ["", ""]}
    )
    man = pd.concat([kn, rs, main_pool, blind_pool], ignore_index=True)
    exp_p2 = pd.concat([main_pool, blind_pool], ignore_index=True)

    p1 = pd.concat(
        [
            kn[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(
                w13c1_h2=kn["ref_w13c1_h2"],
                w13c1_h1_bce=kn["ref_w13c1_h1_bce"],
                cos_A_ema=np.nan,
                cos_B_ema=np.nan,
                cos_sim67=np.nan,
                cos_final30B=np.nan,
                flare_v2=np.nan,
            ),
            rs[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(
                w13c1_h2=np.nan,
                w13c1_h1_bce=np.nan,
                cos_A_ema=rs["ref_ens4_mean"],
                cos_B_ema=rs["ref_ens4_mean"],
                cos_sim67=rs["ref_ens4_mean"],
                cos_final30B=rs["ref_ens4_mean"],
                flare_v2=rs["ref_flare_v2"],
            ),
        ],
        ignore_index=True,
    )
    gl = rs[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(glacier_v2=rs["ref_glacier_v2"])
    fl1 = rs[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(flare_v1=rs["ref_flare_v1"])

    # (a) 1 finite blind row + 0 main rows -> MUST FAIL
    ana_blind_only = pd.DataFrame({"dataset": ["ds"], "molecule_id": ["blind__m0"], "key": ["B0"], "anacross_pot": [0.2]})
    r_a = R10.strict_parity_report(man, p1, gl, fl1, ana_blind_only, expected_anacross=exp_p2)
    assert r_a["passed"] is False and r_a["channels"]["anacross"]["passed"] is False

    # (b) all-NaN blind scores -> MUST FAIL
    ana_nan_blind = pd.DataFrame(
        {
            "dataset": ["ds", "ds", "ds", "ds"],
            "molecule_id": ["m0", "m0", "blind__m0", "blind__m0"],
            "key": ["A0", "A1", "B0", "B1"],
            "anacross_pot": [0.1, 0.2, np.nan, np.nan],
        }
    )
    r_b = R10.strict_parity_report(man, p1, gl, fl1, ana_nan_blind, expected_anacross=exp_p2)
    assert r_b["passed"] is False and r_b["channels"]["anacross"]["passed"] is False

    # (c) missing 1 expected main key -> MUST FAIL
    ana_miss_main = ana_nan_blind.iloc[[0, 2, 3]].copy()
    ana_miss_main["anacross_pot"] = [0.1, 0.2, 0.3]
    r_c = R10.strict_parity_report(man, p1, gl, fl1, ana_miss_main, expected_anacross=exp_p2)
    assert r_c["passed"] is False and r_c["channels"]["anacross"]["missing_main_keys"] == 1

    # (d) complete finite main + blind -> PASS
    ana_good = pd.DataFrame(
        {
            "dataset": ["ds", "ds", "ds", "ds"],
            "molecule_id": ["m0", "m0", "blind__m0", "blind__m0"],
            "key": ["A0", "A1", "B0", "B1"],
            "anacross_pot": [0.1, 0.2, -0.1, 0.3],
        }
    )
    r_d = R10.strict_parity_report(man, p1, gl, fl1, ana_good, expected_anacross=exp_p2)
    assert r_d["passed"] is True and r_d["channels"]["anacross"]["passed"] is True


# -------------------------------------------------------------------------------------- Round-2 Finding #2 regression
def test_run_fingerprint_covers_all_code_pack_and_inputs_r2(tmp_path: Path):
    code_root = tmp_path / "repo"
    (code_root / "pipeline" / "haystack_10k").mkdir(parents=True)
    (code_root / "pipeline" / "isomer_rank").mkdir(parents=True)
    init_py = code_root / "pipeline" / "haystack_10k" / "__init__.py"
    model_py = code_root / "pipeline" / "isomer_rank" / "model.py"
    init_py.write_text("X = 1\n")
    model_py.write_text("Y = 1\n")

    pack = tmp_path / "pack"
    (pack / "anacross_ref").mkdir(parents=True)
    ref_file = pack / "anacross_ref" / "ref_structs_v1.parquet"
    ref_file.write_bytes(b"ref-v1")
    (pack / "plan.json").write_text(json.dumps({"files": [{"rel": "ckpt.pt"}]}))

    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    ckpt = inputs_dir / "ckpt.pt"
    ckpt.write_bytes(b"weights-v1")

    base_fp = R10.compute_run_fingerprint(pack, {"device": "cpu"}, inputs_root=inputs_dir, code_root=code_root)

    # 1. Mutate haystack_10k/__init__.py
    init_py.write_text("X = 2\n")
    assert R10.compute_run_fingerprint(pack, {"device": "cpu"}, inputs_root=inputs_dir, code_root=code_root) != base_fp
    init_py.write_text("X = 1\n")

    # 2. Mutate isomer_rank/model.py
    model_py.write_text("Y = 2\n")
    assert R10.compute_run_fingerprint(pack, {"device": "cpu"}, inputs_root=inputs_dir, code_root=code_root) != base_fp
    model_py.write_text("Y = 1\n")

    # 3. Mutate reference file in pack/anacross_ref/
    ref_file.write_bytes(b"ref-v2")
    assert R10.compute_run_fingerprint(pack, {"device": "cpu"}, inputs_root=inputs_dir, code_root=code_root) != base_fp
    ref_file.write_bytes(b"ref-v1")

    # 4. Mutate checkpoint in inputs_dir
    ckpt.write_bytes(b"weights-v2")
    assert R10.compute_run_fingerprint(pack, {"device": "cpu"}, inputs_root=inputs_dir, code_root=code_root) != base_fp


# -------------------------------------------------------------------------------------- Round-2 Finding #3 regression
def test_checkpoint_valid_rejects_tampered_parquet_r2(tmp_path: Path):
    df = pd.DataFrame({"dataset": ["ds"], "molecule_id": ["m1"], "key": ["K1"], "parity_kind": [""]})
    ckpt = tmp_path / "anacross.parquet"
    R10._write_checkpoint(df, ckpt, run_fp="fp123")
    ok_before, _ = R10.checkpoint_valid(ckpt, expected_fp="fp123", expected_rows=1, expected_keys_sha256=R10._keys_digest(df))
    assert ok_before is True

    # Tamper with the parquet contents while leaving anacross.meta.json untouched!
    tampered = pd.DataFrame({"dataset": ["ds"], "molecule_id": ["m1"], "key": ["K_TAMPERED"], "parity_kind": [""]})
    tampered.to_parquet(ckpt, index=False)
    ok_after, _ = R10.checkpoint_valid(ckpt, expected_fp="fp123", expected_rows=1, expected_keys_sha256=R10._keys_digest(df))
    assert ok_after is False


# -------------------------------------------------------------------------------------- Round-2 Finding #4 regression
def test_launcher_stop_failure_returns_nonzero_and_records_stop_ok_false_r2(tmp_path: Path, monkeypatch):
    from pipeline import colab_job as CJ

    pack = tmp_path / "pack"
    pack.mkdir()
    pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["K"], "smiles": ["CCO"]}).to_parquet(
        pack / "manifest.parquet", index=False
    )
    (pack / "plan.json").write_text(
        json.dumps({"contains_answers": False, "manifest_rows": 100, "est_phase2_rows": 50})
    )
    uploads = tmp_path / "uploads.json"
    uploads.write_text("[]\n")
    rec_out = tmp_path / "launch_rec.json"

    monkeypatch.setattr(LC10, "check_review", lambda p: {"record": "ok", "commit": "abc"})
    monkeypatch.setattr(CJ, "read_cumulative_cu", lambda p: 0.0)
    monkeypatch.setattr(CJ, "run_colab_job", lambda **kw: {"status": "ok"})
    monkeypatch.setattr(CJ, "force_stop_session", lambda s, m: False)

    with pytest.raises(SystemExit, match="VM stop failed"):
        LC10.main(
            [
                "--confirm-gpu-spend",
                "--reviewer-pass-record",
                str(uploads),
                "--pack",
                str(pack),
                "--uploads",
                str(uploads),
                "--out-dir",
                str(tmp_path / "out"),
                "--record-out",
                str(rec_out),
            ]
        )
    rec = json.loads(rec_out.read_text())
    assert rec["stop_ok"] is False


# -------------------------------------------------------------------------------------- Round-2 Finding #5 regression
def test_read_guard_dnf_filters_reject_unscoped_clauses_r2(tmp_path: Path):
    dev_path = tmp_path / "dev04_cube" / "base_candidates.parquet"
    rec = tmp_path / "rg_dnf.json"
    with ReadGuard(rec) as rg:
        rg.dev_ids = {"m_allowed"}
        # (a) Filter with NO molecule_id predicate -> MUST reject
        with pytest.raises(PermissionError, match="missing molecule_id predicate"):
            rg._validate(dev_path, filters=[("dataset", "==", "foo")], kind="pq.read_table")
        # (b) OR filter where second clause lacks molecule_id -> MUST reject
        with pytest.raises(PermissionError, match="missing molecule_id predicate"):
            rg._validate(
                dev_path,
                filters=[[("molecule_id", "in", ["m_allowed"])], [("dataset", "==", "foo")]],
                kind="pq.read_table",
            )
        # (c) Properly scoped molecule_id predicate -> allowed
        assert rg._validate(dev_path, filters=[("molecule_id", "in", ["m_allowed"])], kind="pq.read_table") is not None


# -------------------------------------------------------------------------------------- Colab MP patch regression
@pytest.mark.slow
def test_chunked_phase1_and_spawn_mp_fallback_bit_exact(monkeypatch):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    from pipeline import fast_chem
    from pipeline.flare.graph_data import featurize_compact_graph
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    from pipeline.subformula_ranker.scorer import _pack_fp5286

    # 1. Partitioning groups strictly by (dataset, molecule_id): 0 split queries when main+parity overlap!
    rows = []
    for q in range(5):
        for k in range(3):
            rows.append({"dataset": "ds", "molecule_id": f"m{q}", "key": f"K{k}", "parity_kind": ""})
    # Overlapping parity rows on m0 and m2
    rows.append({"dataset": "ds", "molecule_id": "m0", "key": "P0", "parity_kind": "known_w13c1"})
    rows.append({"dataset": "ds", "molecule_id": "m2", "key": "P2", "parity_kind": "reach_spectral"})
    rows.append({"dataset": "ds", "molecule_id": "blind__m0", "key": "B0", "parity_kind": ""})
    man = pd.DataFrame(rows)
    chunks = R10.partition_phase1_chunks(man, chunk_queries=2)
    assert len(chunks) == 4  # (m0,m1), (m2,m3), (m4), (blind__m0)
    assert sorted(np.concatenate(chunks).tolist()) == list(range(len(man)))
    seen_q_to_chunk: dict[tuple[str, str], int] = {}
    for ci, ix in enumerate(chunks):
        for d, m in zip(man["dataset"].iloc[ix], man["molecule_id"].iloc[ix]):
            dm = (str(d), str(m))
            if dm in seen_q_to_chunk:
                assert seen_q_to_chunk[dm] == ci, f"Split (dataset, molecule_id) across chunks: {dm}"
            seen_q_to_chunk[dm] = ci

    # 1b. Exact 0.0 bit-identical ens4 + fast_funnel_score between chunked+recomputed and unchunked!
    rng = np.random.default_rng(7)
    full_p1 = man.copy()
    for c in R10.ENS4_COLS + ("flare_v2", "w13c1_h2", "w13c1_h1_bce"):
        full_p1[c] = rng.normal(0.0, 1.0, size=len(full_p1))
    unchunked = R10.recompute_full_ens4_and_funnel(full_p1)
    chunk_parts = []
    for ix in chunks:
        sub = R10.recompute_full_ens4_and_funnel(full_p1.iloc[ix].reset_index(drop=True))
        chunk_parts.append((ix, sub))
    all_ix = np.concatenate([ix for ix, _ in chunk_parts])
    all_df = pd.concat([df_c for _, df_c in chunk_parts], ignore_index=True)
    recomb = R10.recompute_full_ens4_and_funnel(all_df.iloc[np.argsort(all_ix, kind="stable")].reset_index(drop=True))
    assert np.array_equal(recomb["ens4"].to_numpy(), unchunked["ens4"].to_numpy(), equal_nan=True)
    assert np.array_equal(recomb["fast_funnel_score"].to_numpy(), unchunked["fast_funnel_score"].to_numpy(), equal_nan=True)

    # 2. Spawn MP fallback for ens4 is 0.0 bit-identical to native fast_chem.batch_tier1_featurize
    smis = [
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Oc1ccccc1C(=O)O",
    ] * 8
    nat_lens, nat_idx, nat_cnt = fast_chem.batch_tier1_featurize(smis, include_compkey=False)["ens4"]
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=R10._worker_init_rdkit,
    ) as pool:
        mp_lens, mp_idx, mp_cnt = R10.featurize_ens4_mp(smis, feat_pool=pool, n_threads=2, subchunk=8)
    assert np.array_equal(mp_lens, nat_lens)
    assert np.array_equal(mp_idx, nat_idx)
    assert np.array_equal(mp_cnt, nat_cnt)

    # 3. _worker_w13_feat_chunk matches direct SubformulaRankerScorer featurization bit-for-bit
    w13_res = R10._worker_w13_feat_chunk(smis[:4])
    for smi, g_w, fp_w in w13_res:
        g_ref = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
        fp_ref = _pack_fp5286(compute_fp_5286(smi))
        assert g_w is not None and g_ref is not None and fp_w is not None
        assert int(g_w["num_atoms"]) == int(g_ref["num_atoms"])
        assert np.array_equal(fp_w, fp_ref)

    # 4. Launcher passes --processes 10 to remote_10k.py
    assert "--processes 10" in LC10.remote_command(3600, False)


@pytest.mark.slow
def test_anacross_spawn_chem_and_resume_prior_fingerprint(tmp_path: Path, monkeypatch):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    from pipeline.orth_anacross import common as OA_C

    smis = [
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",
    ]
    ref = [OA_C.chem_record(s) for s in smis]
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=R10._worker_init_rdkit,
    ) as pool:
        orig_map = pool.map
        map_calls = []

        def _counting_map(fn, it):
            items = list(it)
            map_calls.append(len(items))
            return orig_map(fn, items)

        monkeypatch.setattr(pool, "map", _counting_map)
        # chunk_size=1, log_every=4 -> 4 chunks in 1 wave -> exercises pool.map across multiple chunks!
        got = R10.compute_anacross_chem_spawn(smis, feat_pool=pool, n_threads=2, chunk_size=1, log_every=4)
    assert map_calls and map_calls[0] == 4
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert g is not None and r is not None
        assert g["smiles"] == r["smiles"]
        assert g["ik14"] == r["ik14"]
        assert g["mass"] == pytest.approx(r["mass"], abs=1e-12)
        for k in ("fp1", "fp2", "fp3", "fpm", "elem"):
            assert np.array_equal(g[k], r[k])

    # Injected native failure with >2000 SMILES MUST NOT instantiate ProcessPoolExecutor (no post-CUDA fork!)
    import concurrent.futures as _cf
    from pipeline import fast_chem

    monkeypatch.delenv("MASS_SPEC_DISABLE_FAST_CHEM", raising=False)
    monkeypatch.setattr(fast_chem, "is_available", lambda: True)
    monkeypatch.setattr(fast_chem, "batch_anacross_chem", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected native fail")))

    def _forbid_ppe(*a, **kw):
        raise AssertionError("ProcessPoolExecutor MUST NOT be instantiated after CUDA init!")

    monkeypatch.setattr(_cf, "ProcessPoolExecutor", _forbid_ppe)
    big_smis = ["CCO"] * 2004
    got_fb = R10.compute_anacross_chem_spawn(big_smis, feat_pool=None, n_threads=4, chunk_size=2000, log_every=4000)
    assert len(got_fb) == 2004 and all(x is not None for x in got_fb)

    # --resume-prior-fingerprint validates resume_manifest (settings + input_pack_fp + SHA-256 + schema + row count)
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    (pack_dir / "plan.json").write_text('{"files": []}\n')
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    df = pd.DataFrame({"dataset": ["ds"], "molecule_id": ["m1"], "key": ["K1"], "parity_kind": [""]})
    ckpt = out_dir / "phase1.parquet"
    R10._write_checkpoint(df, ckpt, run_fp="prior_fp_abc")

    cli_opts = {"device": "cuda", "top_funnel": 2000, "top_ens4": 500, "phase1_chunk_queries": 10, "glacier_chunk": 8000}
    rm = R10.build_resume_manifest(out_dir, prior_fp="prior_fp_abc", pack_dir=pack_dir, inputs_root=None, cli_opts=cli_opts)
    cur_in_fp = R10.compute_input_pack_fingerprint(pack_dir, None)

    # Matching manifest passes
    validated = R10.validate_resume_manifest(out_dir, "prior_fp_abc", expected_input_fp=cur_in_fp, expected_cli_opts=cli_opts)
    ok_prior, _ = R10.checkpoint_valid(
        ckpt,
        expected_fp="new_fp_xyz",
        accepted_fps={"new_fp_xyz", "prior_fp_abc"},
        expected_rows=1,
        expected_keys_sha256=R10._keys_digest(df),
        resume_manifest=validated,
        out_root=out_dir,
    )
    assert ok_prior is True

    # Changing ANY setting (e.g. top_funnel) MUST fail closed!
    with pytest.raises(RuntimeError, match="cli_opts mismatch"):
        R10.validate_resume_manifest(
            out_dir,
            "prior_fp_abc",
            expected_input_fp=cur_in_fp,
            expected_cli_opts={**cli_opts, "top_funnel": 1000},
        )
    # Changing input pack MUST fail closed!
    with pytest.raises(RuntimeError, match="input_pack_fingerprint mismatch"):
        R10.validate_resume_manifest(out_dir, "prior_fp_abc", expected_input_fp="deadbeef", expected_cli_opts=cli_opts)
    # Tampering with parquet SHA-256 / schema MUST fail closed even if .meta.json matches!
    bad_rm = {**validated, "files": {"phase1.parquet": {**rm["files"]["phase1.parquet"], "sha256": "0" * 64}}}
    ok_sha, _ = R10.checkpoint_valid(
        ckpt,
        expected_fp="new_fp_xyz",
        accepted_fps={"new_fp_xyz", "prior_fp_abc"},
        expected_rows=1,
        expected_keys_sha256=R10._keys_digest(df),
        resume_manifest=bad_rm,
        out_root=out_dir,
    )
    assert ok_sha is False
    bad_schema_rm = {**validated, "files": {"phase1.parquet": {**rm["files"]["phase1.parquet"], "columns": ["wrong"]}}}
    ok_sch, _ = R10.checkpoint_valid(
        ckpt,
        expected_fp="new_fp_xyz",
        accepted_fps={"new_fp_xyz", "prior_fp_abc"},
        expected_rows=1,
        expected_keys_sha256=R10._keys_digest(df),
        resume_manifest=bad_schema_rm,
        out_root=out_dir,
    )
    assert ok_sch is False

    # Launcher forwards --resume-prior-fingerprint and excludes _glacier_cache with --warning=no-file-changed
    cmd = LC10.remote_command(3600, True, resume_prior_fingerprint="prior_fp_abc")
    assert "--resume-prior-fingerprint prior_fp_abc" in cmd
    assert "--warning=no-file-changed" in cmd
    assert "_glacier_cache" in cmd


def test_strict_parity_cuda_scale_aware_h1_bce():
    """CUDA parity scales w13c1_h1_bce tolerance to 0.02*std(ref) while still failing on corruption."""
    from pipeline.haystack_10k import remote_10k as R10

    rng = np.random.default_rng(7)
    n = 30
    ref_h1 = rng.uniform(-480.0, 180.0, size=n)
    ref_h2 = rng.uniform(0.6, 1.0, size=n)
    ref_gl = rng.uniform(0.0, 0.65, size=n)
    man = pd.DataFrame(
        {
            "dataset": ["ds"] * (2 * n + 2),
            "molecule_id": [f"k{i}" for i in range(n)] + [f"r{i}" for i in range(n)] + ["m0", "m0"],
            "key": [f"K{i}" for i in range(n)] + [f"R{i}" for i in range(n)] + ["A", "B"],
            "smiles": ["CCO"] * (2 * n + 2),
            "parity_kind": ["known_w13c1"] * n + ["reach_spectral"] * n + ["", ""],
            "ref_w13c1_h2": list(ref_h2) + [np.nan] * (n + 2),
            "ref_w13c1_h1_bce": list(ref_h1) + [np.nan] * (n + 2),
            "ref_ens4_mean": [np.nan] * n + [0.5] * n + [np.nan, np.nan],
            "ref_flare_v2": [np.nan] * n + [0.5] * n + [np.nan, np.nan],
            "ref_flare_v1": [np.nan] * n + [0.5] * n + [np.nan, np.nan],
            "ref_glacier_v2": [np.nan] * n + list(ref_gl) + [np.nan, np.nan],
        }
    )
    p1 = man[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    p1["w13c1_h2"] = list(ref_h2 + 0.0015) + [0.0] * (n + 2)
    p1["w13c1_h1_bce"] = list(ref_h1 * 0.998) + [0.0] * (n + 2)
    for c in R10.ENS4_COLS:
        p1[c] = 0.5
    p1["flare_v2"] = 0.5
    gl = man[man["parity_kind"] == "reach_spectral"][["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    gl["glacier_v2"] = ref_gl + 0.00025
    fl1 = gl[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    fl1["flare_v1"] = 0.5
    ana = pd.DataFrame({"dataset": ["ds", "ds"], "molecule_id": ["m0", "m0"], "key": ["A", "B"], "anacross_pot": [0.1, -0.1]})

    rep = R10.strict_parity_report(man, p1, gl, fl1, ana, is_cuda=True)
    assert rep["passed"] is True
    assert rep["channels"]["w13c1_h1_bce"]["passed"] is True
    assert rep["channels"]["w13c1_h2"]["passed"] is True
    assert rep["channels"]["glacier_v2"]["passed"] is True

    # Corrupted w13c1_h1_bce (sign flip / scale break) MUST still fail closed!
    p1_bad = p1.copy()
    p1_bad.loc[p1_bad["parity_kind"] == "known_w13c1", "w13c1_h1_bce"] = -ref_h1
    rep_bad = R10.strict_parity_report(man, p1_bad, gl, fl1, ana, is_cuda=True)
    assert rep_bad["passed"] is False
    assert rep_bad["channels"]["w13c1_h1_bce"]["passed"] is False

    # Single-row sign flip (29/30 = 96.7%, or 149/150 = 99.3%) MUST fail because min_sign_agree=1.0!
    p1_one_flip = p1.copy()
    first_kn = p1_one_flip.index[p1_one_flip["parity_kind"] == "known_w13c1"][0]
    p1_one_flip.loc[first_kn, "w13c1_h1_bce"] = -abs(ref_h1[0]) if ref_h1[0] > 0 else abs(ref_h1[0])
    rep_flip = R10.strict_parity_report(man, p1_one_flip, gl, fl1, ana, is_cuda=True)
    assert rep_flip["channels"]["w13c1_h1_bce"]["passed"] is False
    assert any("sign_agreement" in r for r in rep_flip["channels"]["w13c1_h1_bce"]["reasons"])

    # Single-row sign flip on FLARE v1 and FLARE v2 (149/150 = 99.3% > 0.99) MUST fail because min_sign_agree=1.0!
    n_fl = 150
    man_fl = pd.DataFrame(
        {
            "dataset": ["ds"] * (n_fl + 2),
            "molecule_id": [f"r{i}" for i in range(n_fl)] + ["m0", "m0"],
            "key": [f"R{i}" for i in range(n_fl)] + ["A", "B"],
            "smiles": ["CCO"] * (n_fl + 2),
            "parity_kind": ["reach_spectral"] * n_fl + ["", ""],
            "ref_w13c1_h2": [np.nan] * (n_fl + 2),
            "ref_w13c1_h1_bce": [np.nan] * (n_fl + 2),
            "ref_ens4_mean": [0.5] * n_fl + [np.nan, np.nan],
            "ref_flare_v2": [0.5] * n_fl + [np.nan, np.nan],
            "ref_flare_v1": [0.5] * n_fl + [np.nan, np.nan],
            "ref_glacier_v2": [0.5] * n_fl + [np.nan, np.nan],
        }
    )
    p1_fl = man_fl[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    p1_fl["w13c1_h2"] = 0.0
    p1_fl["w13c1_h1_bce"] = 0.0
    for c in R10.ENS4_COLS:
        p1_fl[c] = 0.5
    p1_fl["flare_v2"] = 0.5
    p1_fl.loc[0, "flare_v2"] = -0.0005  # tiny sign flip on 1/150 row (149/150 = 0.9933)
    fl1_fl = man_fl[man_fl["parity_kind"] == "reach_spectral"][["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    fl1_fl["flare_v1"] = 0.5
    fl1_fl.loc[0, "flare_v1"] = -0.0005
    gl_fl = fl1_fl[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    gl_fl["glacier_v2"] = 0.5
    rep_fl = R10.strict_parity_report(man_fl, p1_fl, gl_fl, fl1_fl, ana, is_cuda=True)
    assert rep_fl["channels"]["flare_v2"]["passed"] is False
    assert any("sign_agreement" in r for r in rep_fl["channels"]["flare_v2"]["reasons"])
    assert rep_fl["channels"]["flare_v1"]["passed"] is False
    assert any("sign_agreement" in r for r in rep_fl["channels"]["flare_v1"]["reasons"])

    # Verify measured 1x L4 extrapolation uses true 43.7 rows/s full-51-chunk GLACIER rate (NOT inflated 191.2!)
    from pipeline.haystack_10k import analyze_10k as A10

    l4 = A10.project_measured_l4_minutes(
        500,
        {
            "phase1": {"phase1_total_s": 2089.51, "ens4": {"rows": 991420}},
            "glacier": {"mols_per_s": 191.2},  # resumed status.json rate MUST be ignored
            "flare_v1": {"mols_per_s": 1217.0},
            "anacross": {"mols_per_s": 121.3},
        },
    )
    assert l4 is not None
    assert l4["phase1_fast_funnel_min"] == pytest.approx(140.5, abs=0.2)
    assert l4["measured_rates_mols_per_s"]["glacier_v2_full51_unresumed"] == pytest.approx(43.7, abs=0.1)
    assert l4["measured_rates_mols_per_s"]["glacier_v2_resumed14_gnps_only"] == pytest.approx(52.6, abs=0.1)
    assert l4["total_1xl4_min"] == pytest.approx(247.0, abs=0.3)
    assert l4["ideal_2x_scaling_min"] == pytest.approx(123.5, abs=0.2)
