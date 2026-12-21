"""Join the fixed arms and compute paired cross-adduct minus same-adduct readings."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from pipeline.results.w15_ma0d_seed_parent import run_nested_oof as R


def compare_dev(cross, same):
    def coordinate(r):
        return r["dataset"], r["molecule_id"]
    assert [coordinate(r) for r in cross] == [coordinate(r) for r in same]
    assert len({coordinate(r) for r in cross}) == len(cross)
    for c, s in zip(cross, same):
        assert (c["baseline_a"], c["baseline_b"], c["annotated"]) == (s["baseline_a"], s["baseline_b"], s["annotated"])
    ds = np.array([r["dataset"] for r in cross])
    ann = np.array([r["annotated"] for r in cross], dtype=bool)
    da = np.array([c["treatment_a"]-s["treatment_a"] for c, s in zip(cross, same)])
    db = np.array([c["treatment_b"]-s["treatment_b"] for c, s in zip(cross, same)])
    masks = {
        "enveda_0_4": ds == "enveda_natural_products",
        "timsbench": ds == "timsbench_plant_standards",
        "enveda_0_4+timsbench": np.isin(ds, ["enveda_natural_products", "timsbench_plant_standards"]),
        "public_np_0_4": ds == "public_natural_products",
        "gnps_timstof_stress_0_4": ds == "gnps_timstof_stress",
        "np_annotated": ann, "dev_pubchem_only": ~ann, "dev04_all": np.ones(len(ds), dtype=bool),
    }
    result = {name: {"cond_a": R.mean_ci(da[mask]), "cond_b": R.mean_ci(db[mask]),
        "joint_6_1": R.mean_ci((.635*da+.365*db)[mask])} for name, mask in masks.items()}
    result["enveda_timsbench_all_per_molecule"] = [{"dataset": r["dataset"], "molecule_id": r["molecule_id"],
        "cond_a_diff": float(da[i]), "cond_b_diff": float(db[i]), "joint_diff": float(.635*da[i]+.365*db[i])}
        for i, r in enumerate(cross) if masks["enveda_0_4+timsbench"][i]]
    result["enveda_timsbench_cond_a_regressions"] = int((da[masks["enveda_0_4+timsbench"]] < 0).sum())
    return result


def board_arrays(reading):
    return {k: np.asarray(v) if k.endswith("_arr") else v for k, v in reading.items()}


def main():
    dest = Path(__file__).resolve().parent
    arms = {a: json.loads((dest / f"nested_oof_report_{a}.json").read_text()) for a in ("same", "cross")}
    for a, report in arms.items():
        assert not report["smoke"]
        assert not report["casmi_files_read"] and not report["sealed_1_3_read"] and not report["external_check_read"]
        assert report["protocol"]["n_boot"] == 10_000 and not report["protocol"]["p_shipped_in_allocator"]
    sb, cb = (arms[a]["board_per_query_readings"] for a in ("same", "cross"))
    for k in ("mrr_arr", "strata_arr", "clusters_arr", "h_top1_values", "query_ids"):
        assert sb["w14_full"][k] == cb["w14_full"][k], f"baseline differs between fixed runs: {k}"
    assert sb["ma0d"]["query_ids"] == cb["ma0d"]["query_ids"]
    cross_minus_same = dict(dev_2_3=R.paired_bootstrap_presets(board_arrays(cb["ma0d"]), board_arrays(sb["ma0d"])),
        dev04={mode: compare_dev(arms["cross"]["dev04"][mode]["per_query_readings"],
            arms["same"]["dev04"][mode]["per_query_readings"]) for mode in ("noref", "twins")})
    coverage = {scope: json.loads((dest / f"coverage_{scope}.json").read_text()) for scope in ("dev04", "dev_2_3")}
    supported_gate = "PASS" if all(c["MA1B_COVERAGE_GATE"] == "PASS" for c in coverage.values()) else "FAIL"
    availability_path = dest / "all_adduct_availability.json"
    availability = json.loads(availability_path.read_text()) if availability_path.is_file() else None
    if availability is not None:
        assert availability["complete"]
    coverage_gate = availability["MA1B_COVERAGE_GATE"] if availability is not None else supported_gate
    historical_gap = json.loads((dest / "historical_guard_gap.json").read_text())
    report = dict(schema_version="w15_ma0d_three_arm/v1", arms={"0": "w14_full", "1": "same-adduct grounding", "2": "cross-adduct grounding"},
        protocol=arms["same"]["protocol"], baseline_reproduces_exactly=True,
        arm1_vs_arm0={"dev_2_3": arms["same"]["dev_2_3"]["ma0d_vs_w14_full"],
            "dev04": {m: arms["same"]["dev04"][m]["ma0d_vs_w14_full"] for m in ("noref", "twins")}},
        arm2_vs_arm0={"dev_2_3": arms["cross"]["dev_2_3"]["ma0d_vs_w14_full"],
            "dev04": {m: arms["cross"]["dev04"][m]["ma0d_vs_w14_full"] for m in ("noref", "twins")}},
        arm2_vs_arm1=cross_minus_same,
        coverage=coverage,
        all_adduct_availability=availability,
        all_adduct_audit_complete=availability is not None,
        MATCHING_SUPPORTED_COVERAGE_GATE=supported_gate,
        coverage_gate_definition="all-reference-adduct measured availability" if availability is not None else "matching-supported scope only; exhaustive audit pending",
        MA1B_COVERAGE_GATE=coverage_gate, cumulative_0492_reports=[f"nested_oof_report_{a}.json" for a in arms],
        corrected_run_receipts={a: {k: r[k] for k in ("casmi_files_read", "sealed_1_3_read", "external_check_read", "nondev_rows_observed", "guarded_reads")} for a, r in arms.items()},
        historical_read_gap=historical_gap,
        casmi_files_read=sum(r["casmi_files_read"] for r in arms.values()),
        sealed_1_3_read=any(r["sealed_1_3_read"] for r in arms.values()),
        external_check_read=bool(historical_gap["external_check_read"] or any(r["external_check_read"] for r in arms.values())),
        receipt_scope="whole session, including disclosed historical gap; corrected-run receipts are separate")
    (dest / "nested_oof_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Wrote three-arm paired report; baseline reproduces exactly.", flush=True)


if __name__ == "__main__":
    main()
