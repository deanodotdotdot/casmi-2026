"""Unit tests for 4 Dec 2026 judge.py LAO incremental gates and CI-positive bundling diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import judge


def _make_synthetic_molecules(
    n_enveda: int = 20,
    n_timsbench: int = 10,
    n_pubnp_ann: int = 970,
    n_gnps_pubonly: int = 100,
) -> pd.DataFrame:
    rows = []
    idx = 0
    for ds, n, pubonly in [
        ("enveda_natural_products", n_enveda, False),
        ("timsbench_plant_standards", n_timsbench, False),
        ("public_natural_products", n_pubnp_ann, False),
        ("gnps_timstof_stress", n_gnps_pubonly, True),
    ]:
        for j in range(n):
            rows.append({
                "molecule_id": f"m_{idx:05d}",
                "dataset": ds,
                "fold": str(idx % 5),
                "pubchem_only": pubonly,
                "is_dev04": True,
                "neutral_mass": 300.0 if (j % 2 == 0) else 450.0,
                "is_light_le348": (j % 2 == 0),
                "has_non_mh": False,
                "has_na_k": False,
                "has_formate_cl": False,
                "has_pos": True,
                "has_neg": False,
                "n_spectra": 2,
                "in_fast_canary": j < 5,
                "element_class": "CHO" if (j % 2 == 0) else "CHNO",
            })
            idx += 1
    return pd.DataFrame(rows)


def _make_pm(mids: list[str], rr: np.ndarray, place: np.ndarray, n_gen: np.ndarray | None = None) -> pd.DataFrame:
    df = pd.DataFrame({
        "molecule_id": mids,
        "place_noref": place.astype(np.float64),
        "rr_noref": rr.astype(np.float64),
    })
    if n_gen is not None:
        df["n_gen_in_top25"] = n_gen.astype(np.float64)
    return df


def test_lao_legacy_mode_backward_compatible() -> None:
    mols = _make_synthetic_molecules(n_enveda=10, n_timsbench=5, n_pubnp_ann=85, n_gnps_pubonly=20)
    mids = mols["molecule_id"].tolist()
    n = len(mids)
    base_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0))
    var_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0), n_gen=np.full(n, 2.5))
    var_B = _make_pm(mids, np.full(n, 0.1), np.full(n, 10.0))

    # Legacy mode still drops on mean_gen_in_top25 > 2.0
    res_leg = judge.evaluate_lao(mols, base_A, var_A, var_B, verdict_mode="legacy", n_boot=500)
    assert res_leg["verdict_mode"] == "legacy"
    assert res_leg["verdict"] == "DROP"
    assert any("2.0" in r for r in res_leg["reasons"])


def test_lao_incremental_ci_positive_keep_and_inconclusive() -> None:
    mols = _make_synthetic_molecules(n_enveda=20, n_timsbench=10, n_pubnp_ann=170, n_gnps_pubonly=50)
    mids = mols["molecule_id"].tolist()
    n = len(mids)

    base_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0))
    br_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0))
    br_B = _make_pm(mids, np.full(n, 0.10), np.full(n, 10.0))

    # Candidate adds consistent Cond-B gain across 30 public_np_annotated mols, zero harm, mean_gen=3.5
    var_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0), n_gen=np.full(n, 3.5))
    rr_vB = np.full(n, 0.10)
    rr_vB[30:60] = 0.50  # +0.40 on 30 public_np molecules -> ΔNet@25% CI strictly > 0
    var_B = _make_pm(mids, rr_vB, np.where(rr_vB > 0.1, 2.0, 10.0))

    res = judge.evaluate_lao(
        mols, base_A, var_A, var_B,
        base_reach_A=br_A, base_reach_B=br_B,
        verdict_mode="incremental", n_boot=2000,
    )
    assert res["verdict_mode"] == "incremental"
    assert res["has_baseline_lao"] is True
    assert res["verdict"] == "KEEP", res["reasons"]
    assert res["slices"]["np_annotated"]["delta_net_p25_ci95"][0] > 0.0
    assert "timsbench" in res["slices"]

    # Noisy candidate with mixed +1/-1 (worse > 0, CI straddling 0) -> INCONCLUSIVE
    rr_vB_noisy = np.full(n, 0.10)
    rr_vB_noisy[30] = 0.20
    rr_vB_noisy[31] = 0.05
    var_B_noisy = _make_pm(mids, rr_vB_noisy, np.full(n, 10.0))
    res_inc = judge.evaluate_lao(
        mols, base_A, var_A, var_B_noisy,
        base_reach_A=br_A, base_reach_B=br_B,
        verdict_mode="incremental", n_boot=2000,
    )
    assert res_inc["verdict"] == "INCONCLUSIVE"


def test_lao_incremental_h_top1_and_guard_boundaries() -> None:
    # 20 enveda + 10 timsbench + 970 public_np = 1,000 np_annotated (so 1 flip = -0.0010 >= -0.0015; 2 flips = -0.0020 < -0.0015)
    mols = _make_synthetic_molecules(n_enveda=20, n_timsbench=10, n_pubnp_ann=970, n_gnps_pubonly=100)
    mids = mols["molecule_id"].tolist()
    n = len(mids)

    base_pl = np.full(n, 1.0)
    base_rr = np.full(n, 1.0)
    base_A = _make_pm(mids, base_rr, base_pl)
    br_A = _make_pm(mids, base_rr, base_pl)
    br_B = _make_pm(mids, np.zeros(n), np.full(n, np.nan))

    # Strong positive Cond-B gain across 80 public_np molecules
    rr_vB = np.zeros(n)
    rr_vB[50:130] = 0.50
    var_B = _make_pm(mids, rr_vB, np.where(rr_vB > 0, 2.0, np.nan))

    # 1) 1 flip on public_np (H_top1 = -0.0010 >= -0.0015, enveda_0_4 H_top1 = 0.0) -> KEEP
    pl_1 = base_pl.copy()
    rr_1 = base_rr.copy()
    pl_1[40] = 2.0
    rr_1[40] = 0.5
    var_A_1 = _make_pm(mids, rr_1, pl_1, n_gen=np.full(n, 3.5))
    res_1 = judge.evaluate_lao(mols, base_A, var_A_1, var_B, base_reach_A=br_A, base_reach_B=br_B, verdict_mode="incremental", n_boot=1000)
    assert res_1["verdict"] == "KEEP", res_1["reasons"]
    assert res_1["slices"]["np_annotated"]["H_top1"] == -0.001

    # 2) 2 flips on public_np (H_top1 = -0.0020 < -0.0015) -> DROP
    pl_2 = pl_1.copy()
    rr_2 = rr_1.copy()
    pl_2[41] = 2.0
    rr_2[41] = 0.5
    var_A_2 = _make_pm(mids, rr_2, pl_2, n_gen=np.full(n, 3.0))
    res_2 = judge.evaluate_lao(mols, base_A, var_A_2, var_B, base_reach_A=br_A, base_reach_B=br_B, verdict_mode="incremental", n_boot=1000)
    assert res_2["verdict"] == "DROP"
    assert any("-0.0015" in r for r in res_2["reasons"])

    # 3) Even 1 flip on enveda_0_4 (idx 0) -> DROP despite np_annotated H_top1 = -0.0010
    pl_env = base_pl.copy()
    rr_env = base_rr.copy()
    pl_env[0] = 2.0
    rr_env[0] = 0.5
    var_A_env = _make_pm(mids, rr_env, pl_env, n_gen=np.full(n, 2.0))
    res_env = judge.evaluate_lao(mols, base_A, var_A_env, var_B, base_reach_A=br_A, base_reach_B=br_B, verdict_mode="incremental", n_boot=1000)
    assert res_env["verdict"] == "DROP"
    assert any("enveda_0_4 H_top1" in r for r in res_env["reasons"])

    # 4) mean_gen_in_top25 = 3.6 > 3.5 -> DROP
    var_A_flood = _make_pm(mids, base_rr, base_pl, n_gen=np.full(n, 3.6))
    res_flood = judge.evaluate_lao(mols, base_A, var_A_flood, var_B, base_reach_A=br_A, base_reach_B=br_B, verdict_mode="incremental", n_boot=1000)
    assert res_flood["verdict"] == "DROP"
    assert any("3.5" in r for r in res_flood["reasons"])

    # 5) dev_pubchem_only ΔNet@25% < -0.0005 -> DROP
    rr_pub = base_rr.copy()
    rr_pub[1000] = 0.90  # -0.10 on 1/100 pubchem_only -> H=-0.001, ΔNet@25%=-0.00075 < -0.0005
    var_A_pub = _make_pm(mids, rr_pub, base_pl, n_gen=np.full(n, 2.0))
    res_pub = judge.evaluate_lao(mols, base_A, var_A_pub, var_B, base_reach_A=br_A, base_reach_B=br_B, verdict_mode="incremental", n_boot=1000)
    assert res_pub["verdict"] == "DROP"
    assert any("dev_pubchem_only ΔNet@25%" in r for r in res_pub["reasons"])


def test_lao_incremental_zero_loss_and_combined_stack_timstof() -> None:
    mols = _make_synthetic_molecules(n_enveda=20, n_timsbench=10, n_pubnp_ann=70, n_gnps_pubonly=20)
    mids = mols["molecule_id"].tolist()
    n = len(mids)
    base_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0))
    br_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0))
    br_B = _make_pm(mids, np.zeros(n), np.full(n, np.nan))
    var_A = _make_pm(mids, np.full(n, 0.5), np.full(n, 2.0), n_gen=np.full(n, 1.0))

    # Zero-loss (worse==0) with positive enveda_0_4 on 1 molecule (CI touches 0, but strictly zero-loss) -> KEEP
    rr_vB = np.zeros(n)
    rr_vB[0] = 0.5
    var_B = _make_pm(mids, rr_vB, np.where(rr_vB > 0, 2.0, np.nan))
    res_zl = judge.evaluate_lao(mols, base_A, var_A, var_B, base_reach_A=br_A, base_reach_B=br_B, verdict_mode="incremental", n_boot=1000)
    assert res_zl["verdict"] == "KEEP", res_zl["reasons"]
    assert "zero-loss" in res_zl["reasons"][0].lower()

    # Zero-loss with Cond-C recall gain -> KEEP even with 0 Cond-B change
    var_B_zero = _make_pm(mids, np.zeros(n), np.full(n, np.nan))
    res_cc = judge.evaluate_lao(
        mols, base_A, var_A, var_B_zero,
        base_reach_A=br_A, base_reach_B=br_B,
        verdict_mode="incremental", cond_c_recall_gain=0.05, n_boot=500,
    )
    assert res_cc["verdict"] == "KEEP", res_cc["reasons"]

    # Combined-stack mode rejects even a tiny negative timsTOF delta (-0.0005 < 0.0000)
    rr_vB_reg = np.zeros(n)
    rr_vB_reg[30:70] = 0.50
    br_B_reg = np.zeros(n)
    br_B_reg[0] = 0.04  # enveda delta_net_p25 = -0.04 * 0.25 / 20 = -0.0005
    res_comb = judge.evaluate_lao(
        mols, base_A, var_A,
        _make_pm(mids, rr_vB_reg, np.where(rr_vB_reg > 0, 2.0, np.nan)),
        base_reach_A=br_A,
        base_reach_B=_make_pm(mids, br_B_reg, np.full(n, 25.0)),
        verdict_mode="incremental", combined_stack=True, n_boot=1000,
    )
    assert res_comb["verdict"] == "DROP"
    assert any("combined-stack" in r for r in res_comb["reasons"])


def test_ci_positive_bundling_diagnostic() -> None:
    report_good = {
        "noref": {
            "np_0_4": {"n": 1000, "diff": 0.0012, "ci95": [0.0002, 0.0022], "worse": 2},
            "np_cho": {"n": 700, "diff": 0.0015, "ci95": [0.0001, 0.0029], "worse": 1},
            "enveda_0_4": {"n": 168, "diff": -0.0005, "ci95": [-0.0020, 0.0010], "worse": 1},
            "timsbench": {"n": 17, "diff": 0.0, "ci95": [0.0, 0.0], "worse": 0},
            "dev_0_4": {"n": 3370, "diff": 0.0005, "ci95": [0.0001, 0.0009], "worse": 3},
        }
    }
    diag = judge.ci_positive_bundling_diagnostic(report_good, combined_stack=False)
    assert diag["np_0_4_ci_positive"] is True
    assert diag["np_cho_ci_positive"] is True
    assert diag["real_timstof_non_regressing"] is True
    assert diag["eligible_for_bundling"] is True

    # Under combined_stack=True, enveda_0_4 diff=-0.0005 fails real_timstof_non_regressing
    diag_comb = judge.ci_positive_bundling_diagnostic(report_good, combined_stack=True)
    assert diag_comb["enveda_non_regressing"] is False
    assert diag_comb["eligible_for_bundling"] is False
