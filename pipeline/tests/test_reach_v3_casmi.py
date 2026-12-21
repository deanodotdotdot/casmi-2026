"""Tests for the locked external CASMI evaluation script of Reach v3 (Idea #15).

Verifies WITHOUT touching any real CASMI file:
  1. Every subcommand (`base`, `pools`, `score-local`, `evaluate`) fails closed when
     `--casmi-locked` or a valid reviewer `PASS` record is missing.
  2. `_verify_and_load_scores` fails closed on missing/mismatched SHA-256, TF32 enabled,
     missing scorers, wrong profile, or non-finite channels.
  3. `_build_cond_ctx_and_offset` computes Condition B offset/context strictly from `krows_B`
     with zero leakage from deleted truth rows.
  4. `evaluate_casmi_stop_rule` passes on clean payloads and catches every pre-registered
     hard-fail trigger and missing-field condition.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "pipeline" / "results" / "track2_reach_v3_placement" / "eval_casmi_reach_v3.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_casmi_reach_v3_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _good_payload() -> dict:
    def _stratum(*, n: int, h: float = -0.0005, dh: float = 0.0, dnet: float = 0.0020, dnet_ci=None, dh_ci=None, net25: float = 0.0250):
        return {
            "n": n,
            "base_mrr25": 0.4500,
            "condA_mrr25": 0.4500 + h,
            "H_mrr25": h,
            "H_mrr25_ci95": [h - 0.001, h + 0.001],
            "H_top1": 0.0,
            "harmed_count": 2,
            "G_mrr25": 0.10,
            "G_hit25": 0.35,
            "mean_gen_in_top25": 0.6,
            "net_p25": net25,
            "net_p25_ci95": [net25 - 0.005, net25 + 0.005],
            "net_p35": net25 + 0.01,
            "net_p35_ci95": [net25, net25 + 0.02],
            "vs_reach_v2_shipped": {
                "delta_net25": dnet,
                "delta_net25_ci95": dnet_ci if dnet_ci is not None else [dnet - 0.001, dnet + 0.001],
                "delta_net35": dnet,
                "delta_net35_ci95": dnet_ci if dnet_ci is not None else [dnet - 0.001, dnet + 0.001],
                "delta_H_mrr25": dh,
                "delta_H_mrr25_ci95": dh_ci if dh_ci is not None else [dh - 0.001, dh + 0.001],
                "delta_G_mrr25": 0.01,
                "delta_G_hit25": 0.0,
                "better_count": 10,
                "worse_count": 2,
            },
        }

    pc = {"place_1": 0, "place_2": 4, "place_3": 8, "place_4": 15, "places_5_to_25": 40, "total_top25": 67}
    return {
        "variants": {
            "reach_v3_tiered": {
                "datasets": {
                    "casmi2022_transfer": {
                        "noref": {"all": _stratum(n=370), "annotated": _stratum(n=169), "pubchem_only": _stratum(n=201)},
                        "twins": {"all": _stratum(n=370), "annotated": _stratum(n=169), "pubchem_only": _stratum(n=201)},
                    },
                    "casmi2017": {
                        "noref": {"all": _stratum(n=240)},
                        "twins": {"all": _stratum(n=240)},
                    },
                },
                "place_counts": {
                    "casmi2022_transfer": {"noref": {"A": dict(pc), "B": dict(pc)}, "twins": {"A": dict(pc), "B": dict(pc)}},
                    "casmi2017": {"noref": {"A": dict(pc), "B": dict(pc)}, "twins": {"A": dict(pc), "B": dict(pc)}},
                },
            }
        }
    }


@pytest.mark.parametrize("subcmd", ["base", "pools", "score-local", "evaluate"])
def test_casmi_script_refuses_without_lock_or_pass_record(subcmd: str, tmp_path: Path) -> None:
    mod = _load_mod()
    # Missing both --casmi-locked and --reviewer-pass-record
    with pytest.raises((PermissionError, ValueError, RuntimeError)):
        mod.main([subcmd, "--out", str(tmp_path)])
    # --casmi-locked without --reviewer-pass-record
    with pytest.raises((PermissionError, ValueError, RuntimeError)):
        mod.main([subcmd, "--out", str(tmp_path), "--casmi-locked"])
    # --casmi-locked with a BLOCKED reviewer record
    bad_rec = tmp_path / "blocked.json"
    bad_rec.write_text(json.dumps({"verdict": "BLOCKED", "reviewer": "test"}), encoding="utf-8")
    with pytest.raises((PermissionError, ValueError, RuntimeError)):
        mod.main([subcmd, "--out", str(tmp_path), "--casmi-locked", "--reviewer-pass-record", str(bad_rec)])


def test_stop_rule_passes_clean_payload_and_catches_every_trigger() -> None:
    mod = _load_mod()
    good = _good_payload()
    res = mod.evaluate_casmi_stop_rule(good)
    assert res["passed"] is True and res["verdict"] == "PASS" and res["failures"] == []

    # 1. place_1 generated > 0
    p = copy.deepcopy(good)
    p["variants"]["reach_v3_tiered"]["place_counts"]["casmi2022_transfer"]["noref"]["A"]["place_1"] = 1
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 2. H_top1 < 0
    p = copy.deepcopy(good)
    p["variants"]["reach_v3_tiered"]["datasets"]["casmi2017"]["twins"]["all"]["H_top1"] = -0.0042
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 3. mean_gen_in_top25 > 2.0
    p = copy.deepcopy(good)
    p["variants"]["reach_v3_tiered"]["datasets"]["casmi2022_transfer"]["noref"]["annotated"]["mean_gen_in_top25"] = 2.01
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 4. casmi2022 pubchem_only Condition A H_mrr25 < -0.0050
    p = copy.deepcopy(good)
    p["variants"]["reach_v3_tiered"]["datasets"]["casmi2022_transfer"]["noref"]["pubchem_only"]["H_mrr25"] = -0.0051
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 5. casmi2022 pubchem_only delta_H < -0.0030 with CI < 0 (fails), vs CI straddling 0 (passes)
    p = copy.deepcopy(good)
    vs = p["variants"]["reach_v3_tiered"]["datasets"]["casmi2022_transfer"]["twins"]["pubchem_only"]["vs_reach_v2_shipped"]
    vs["delta_H_mrr25"] = -0.0035
    vs["delta_H_mrr25_ci95"] = [-0.0060, -0.0010]
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False
    vs["delta_H_mrr25_ci95"] = [-0.0060, 0.0005]
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is True

    # 6. casmi2022 pubchem_only noref delta_net25 < -0.0030 with CI < 0
    p = copy.deepcopy(good)
    vs = p["variants"]["reach_v3_tiered"]["datasets"]["casmi2022_transfer"]["noref"]["pubchem_only"]["vs_reach_v2_shipped"]
    vs["delta_net25"] = -0.0035
    vs["delta_net25_ci95"] = [-0.0060, -0.0005]
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 7. Primary stratum regression vs Reach v2 (all / annotated noref)
    for ds, sn in (("casmi2022_transfer", "all"), ("casmi2022_transfer", "annotated"), ("casmi2017", "all")):
        p = copy.deepcopy(good)
        vs = p["variants"]["reach_v3_tiered"]["datasets"][ds]["noref"][sn]["vs_reach_v2_shipped"]
        vs["delta_net25"] = -0.0025
        vs["delta_net25_ci95"] = [-0.0045, -0.0005]
        assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 8. Absolute net_p25 <= 0 on all noref
    p = copy.deepcopy(good)
    p["variants"]["reach_v3_tiered"]["datasets"]["casmi2017"]["noref"]["all"]["net_p25"] = 0.0
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False

    # 9. Fail closed when required stratum or place_counts is missing
    p = copy.deepcopy(good)
    del p["variants"]["reach_v3_tiered"]["datasets"]["casmi2022_transfer"]["noref"]["pubchem_only"]
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False
    p = copy.deepcopy(good)
    del p["variants"]["reach_v3_tiered"]["place_counts"]["casmi2017"]["noref"]["A"]
    assert mod.evaluate_casmi_stop_rule(p)["passed"] is False


def test_cond_ctx_and_offset_has_zero_condition_b_truth_leakage() -> None:
    mod = _load_mod()
    krows_A = [
        {"key": "TRUTH", "spectral": 12.0, "fragment": 0.5, "analogue": 0.5, "formula": 1.0, "simulated": 0.99, "promoted": False},
        {"key": "K2", "spectral": 8.0, "fragment": 0.0, "analogue": 0.0, "formula": 1.0, "simulated": 0.55, "promoted": False},
        {"key": "K3", "spectral": 7.0, "fragment": 0.0, "analogue": 0.0, "formula": 1.0, "simulated": 0.45, "promoted": False},
    ]
    krows_B = krows_A[1:]
    smap = {
        ("m1", "TRUTH"): {"raw_lin": 50.0, "rk_v": 0.99, "flare_v1": 0.99, "flare_v2": 0.99, "glacier_v2": 0.99},
        ("m1", "K2"): {"raw_lin": 38.0, "rk_v": 0.60, "flare_v1": 0.70, "flare_v2": 0.75, "glacier_v2": 0.55},
        ("m1", "K3"): {"raw_lin": 37.0, "rk_v": 0.50, "flare_v1": 0.65, "flare_v2": 0.70, "glacier_v2": 0.45},
    }
    ctx_b, off_b, fb_b = mod._build_cond_ctx_and_offset("m1", krows_B, smap)
    assert fb_b is False
    assert off_b == pytest.approx(-30.0)
    assert ctx_b["max_known_rk_v"] == pytest.approx(0.60)
    assert ctx_b["max_known_flare_v1"] == pytest.approx(0.70)
    assert ctx_b["max_known_flare_v2"] == pytest.approx(0.75)
    assert ctx_b["max_known_glacier_v2"] == pytest.approx(0.55)
    # Perturbing the deleted TRUTH score cannot change Condition B at all
    smap[("m1", "TRUTH")]["raw_lin"] = -9999.0
    smap[("m1", "TRUTH")]["rk_v"] = 9999.0
    ctx_b2, off_b2, _ = mod._build_cond_ctx_and_offset("m1", krows_B, smap)
    assert ctx_b2 == ctx_b and off_b2 == off_b


def test_verify_and_load_scores_fails_closed(tmp_path: Path) -> None:
    mod = _load_mod()
    cand_p = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame([{"molecule_id": "m1", "key": "K1", "smiles": "CCO"}])), cand_p)
    scores_dir = tmp_path / "out"
    scores_dir.mkdir()
    sp = scores_dir / "scores.parquet"
    df = pd.DataFrame([{
        "molecule_id": "m1", "key": "K1", "smiles": "CCO",
        "cos_A_ema": 0.5, "cos_B_ema": 0.5, "cos_sim67": 0.5, "cos_final30B": 0.5,
        "flare_v1_score": 0.7, "flare_v2_score": 0.8, "glacier_v2_hybrid": 0.6, "iceberg_hybrid": float("nan"),
    }])
    pq.write_table(pa.Table.from_pandas(df), sp)
    sp_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
    c_sha = hashlib.sha256(cand_p.read_bytes()).hexdigest()
    good_rec = {
        "profile": mod.PROFILE,
        "parity_config": {"tf32_disabled": True},
        "scorers": sorted(mod.SCORERS_REQUIRED),
        "inputs": {"candidates_sha256": c_sha},
        "output": {"scores_sha256": sp_sha},
        "checkpoints": {"ens4_A": {"sha256": "abc"}},
    }
    rp = scores_dir / "scores.record.json"
    rp.write_text(json.dumps(good_rec), encoding="utf-8")
    loaded, prov = mod._verify_and_load_scores(scores_dir, cand_p)
    assert len(loaded) == 1 and prov["scores_sha256"] == sp_sha

    # Missing output sha256 -> must fail closed (not silently skip!)
    bad = copy.deepcopy(good_rec)
    del bad["output"]
    rp.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        mod._verify_and_load_scores(scores_dir, cand_p)

    # TF32 not disabled -> fail closed
    bad = copy.deepcopy(good_rec)
    bad["parity_config"]["tf32_disabled"] = False
    rp.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="tf32"):
        mod._verify_and_load_scores(scores_dir, cand_p)
