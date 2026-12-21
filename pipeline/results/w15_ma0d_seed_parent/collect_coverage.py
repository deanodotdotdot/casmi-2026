"""Collect scoped raw-pool audit records and reproduce the MA-1B gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.paths import OUT


def main():
    dest = Path(__file__).resolve().parent
    keys = ("pool_rows", "answer_rows", "baseline_measured", "baseline_measured_answers",
            "same_adduct_measured", "same_adduct_measured_answers", "cross_adduct_measured",
            "cross_adduct_measured_answers", "cross_only_rows", "cross_only_answers")
    for scope in ("dev04", "dev_2_3"):
        path = OUT / "w15_ma0d_seed_parent" / scope / "coverage_report.json"
        raw = path.read_bytes()
        report = json.loads(raw)
        assert report["scope"] == scope and not report["partial"]
        assert report["casmi_files_read"] == 0 and not report["sealed_1_3_read"] and not report["external_check_read"]
        if scope == "dev_2_3":
            aggregate = {}
            for mode in ("noref_live", "twins_live", "noref_v3"):
                pools = [v for k, v in report["pools"].items() if k.endswith("/" + mode)]
                counts = {k: sum(p[k] for p in pools) for k in keys}
                counts["cross_adduct_measured_fraction"] = counts["cross_adduct_measured"] / counts["pool_rows"]
                aggregate[mode] = counts
            report["aggregate_by_mode"] = aggregate
        report["MA1B_COVERAGE_GATE"] = "PASS" if all(
            p["cross_adduct_measured_fraction"] >= .65 for p in report["pools"].values()) else "FAIL"
        report["source"] = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        output = dest / f"coverage_{scope}.json"
        if output.is_file():
            assert json.loads(output.read_text())["pools"] == report["pools"], "saved pool readings changed"
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(scope, report["MA1B_COVERAGE_GATE"], flush=True)


if __name__ == "__main__":
    main()
