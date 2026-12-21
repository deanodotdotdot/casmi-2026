"""Locate actual historical-probability fallback jobs in a completed search arm."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def yes(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("population_crossover", "disagreement_particles"))
    arm = parser.parse_args().arm
    worker = ROOT.with_name("mass-spec-dn15-search")
    folder = worker / "results/dn15/search"
    selection = json.loads((folder / f"{arm}_selection.json").read_text())
    ranking = json.loads((folder / f"{arm}_ranking.json").read_text())
    paired = {(r["molecule_id"], r["condition"]): r for r in rows(folder / f"{arm}_paired.csv")}
    scores = {(r["molecule_id"], r["condition"]): r for r in rows(folder / f"{arm}_scored.csv")}
    archive_path = ROOT / "build/dn15_recovery/round10/build/c3_followups/probabilities.parquet"
    assert sha(archive_path) == "8986b52dad859a8b57b98a2f258113b0606b53a47819e35f7b692a7358477eaa"
    archive = pd.read_parquet(archive_path, columns=["molecule_id", "condition", "arm"])
    historical = {(r.molecule_id, r.condition) for r in archive.itertuples(index=False) if r.arm == "mass_feasible"}
    paths = sorted((worker / "build/dn15_search" / arm / "scores").glob("*.json.gz"))
    assert len(paths) == ranking["scored_jobs"]
    records, counts = [], Counter()
    for path in paths:
        mid, condition = path.name.removesuffix(".json.gz").rsplit("_", 1)
        key = mid, condition
        row = paired[key]
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        expected = int(row["base_count"]) > 0 and key not in historical
        assert data["baseline_probability_fallback"] == expected
        legacy = sum(r.get("source") == "legacy_missing_encoder" for r in data["records"])
        assert legacy == (int(row["base_count"]) if expected else 0)
        assert sum(r.get("source") == "new_missing_features" for r in data["records"]) == int(row["added"])
        if not expected:
            continue
        previous, current = yes(row["base_reached"]), yes(row["reached"])
        cost = yes(row["cost_id"]) and condition in ("class1", "exact")
        rr = float(scores[key]["rr"]) if condition != "class1" else None
        counts[condition] += 1
        counts["previously_reached"] += previous
        counts["currently_reached"] += current
        counts["used_for_insertion_cost"] += cost
        counts["currently_scoring_class3"] += rr is not None and rr > 0
        counts["hard_currently_reached"] += current and row["group"] == "would-be 3"
        counts["hard_currently_scoring"] += rr is not None and rr > 0 and row["group"] == "would-be 3"
        records.append({"molecule_id": mid, "condition": condition, "group": row["group"],
                        "previously_reached": previous, "currently_reached": current,
                        "used_for_insertion_cost": cost, "rr": rr, "private_score_payload_sha256": sha(path)})
    assert len(records) == selection["baseline_probability_fallback_jobs"]
    output = {"utc": datetime.now(timezone.utc).isoformat(), "arm": arm,
              "scored_payloads_checked": len(paths), "fallback_jobs": len(records), "counts": dict(counts),
              "all_actual_fallback_flags_match_archive_absence_and_nonempty_baseline": True,
              "all_fallback_legacy_and_new_subchannel_counts_match": True,
              "selection_sha256": sha(folder / f"{arm}_selection.json"),
              "ranking_sha256": sha(folder / f"{arm}_ranking.json"), "auditor_sha256": sha(Path(__file__)),
              "meaning": "Historical probabilities absent; existing baseline candidates use the declared missing-encoder path. This audit locates the measured affected score/cost scope, without changing a score.",
              "rows": records}
    with (ROOT / f"results/dn15/manager/search_{arm}_fallback_review.json").open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in output.items() if k != "rows"}))


if __name__ == "__main__":
    main()
