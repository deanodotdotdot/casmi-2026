"""Review completed cached search generation without interpreting unfinished scores."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def boolean(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("population_crossover", "disagreement_particles"))
    arm = parser.parse_args().arm
    worker = ROOT.with_name("mass-spec-dn15-search")
    folder = worker / "results/dn15/search"
    rows = table(folder / f"{arm}_paired.csv")
    execution = json.loads((folder / f"{arm}_execution.json").read_text())
    coverage = json.loads((folder / f"{arm}_coverage_read.json").read_text())
    assert execution["jobs"] == coverage["jobs"] == len(rows) == 4901
    assert execution["processes"] == 3 and not execution["search_settings_changed"]
    assert coverage["paired_sha256"] == digest(folder / f"{arm}_paired.csv")
    control_path = folder / "mass_feasible_paired.csv"
    assert coverage["control_sha256"] == digest(control_path)
    controls = {(r["molecule_id"], r["condition"]): r for r in table(control_path)}
    original_path = ROOT / "build/dn15_recovery/round10/results/c3_followups/generation.csv"
    original = {(r["molecule_id"], r["condition"]): r for r in table(original_path) if r["arm"] == "mass_feasible"}
    seen = set()
    for row in rows:
        key = row["molecule_id"], row["condition"]
        assert key not in seen
        seen.add(key)
        control, old = controls[key], original[key]
        for field in ("group", "original_panel", "cost_id", "base_count", "base_valid_count", "base_reached", "base_rr"):
            assert row[field] == control[field], (key, field)
        assert int(row["base_count"]) == int(old["n_candidates"])
        assert boolean(row["base_reached"]) == boolean(old["reached"])
        assert not boolean(row["base_reached"]) or boolean(row["reached"])
        assert not boolean(row["reached"]) or boolean(row["raw_reached"])
        assert int(row["attempts"]) == (4096 if int(row["seeds"]) else 0)
        assert int(row["n_candidates"]) == int(row["base_count"]) + int(row["added"])
        assert 0 <= int(row["added"]) <= 600 and int(row["n_candidates"]) <= 900
        assert int(row["n_valid_candidates"]) == int(row["n_candidates"])
        assert int(row["raw_valid_candidates"]) == int(row["base_valid_count"]) + int(row["raw_count"]) - int(row["invalid_key"])
        assert int(row["raw_unique_metric_new"]) >= int(row["added"])
        assert boolean(row["raw_new_reach"]) == (boolean(row["raw_reached"]) and not boolean(row["base_reached"]))
        assert boolean(row["new_reach"]) == (boolean(row["reached"]) and not boolean(row["base_reached"]))
    reused = sum(boolean(r["identical_input_reused"]) for r in rows)
    assert reused == execution["identical_input_reuse_jobs"]
    assert len(rows) - reused == execution["physical_jobs"]
    groups = {}
    for condition in ("exact", "r0.7"):
        groups[condition] = {}
        for group, size in (("would-be A", 894), ("would-be B", 242), ("would-be 3", 1010)):
            selected = [r for r in rows if r["condition"] == condition and r["group"] == group]
            assert len(selected) == size
            groups[condition][group] = {
                "n": size,
                "new_raw": sum(boolean(r["raw_new_reach"]) for r in selected),
                "new_capped": sum(boolean(r["new_reach"]) for r in selected),
                "seeded_jobs": sum(int(r["seeds"]) > 0 for r in selected),
                "cap_filled_jobs": sum(int(r["added"]) == 600 for r in selected),
                "cap_exceeded_jobs": sum(int(r["raw_unique_metric_new"]) > 600 for r in selected),
            }
    checks = []
    source = execution["source"]
    assert source == coverage["generator_source"]
    for name, expected in {**source, "evaluate.py": coverage["evaluation_source_sha256"]}.items():
        relative = "rankers/dn15_search/" + name
        assert digest(worker / relative) == expected
        commits = subprocess.check_output(["git", "-C", str(worker), "log", "--format=%H", "--", relative]).decode().splitlines()
        commit = next(c for c in commits if hashlib.sha256(subprocess.check_output(
            ["git", "-C", str(worker), "show", c + ":" + relative])).hexdigest() == expected)
        checks.append({"path": relative, "original_sha256": expected, "immutable_git_commit": commit, "current_matches": True})
    result = {
        "utc": datetime.now(timezone.utc).isoformat(), "arm": arm, "all_checks_passed": True,
        "all_4901_original_control_counts_and_reach_match": True,
        "all_shared_control_metadata_match": True, "all_baseline_answers_retained": True,
        "all_retained_counts_and_declared_caps_verified": True,
        "raw_count_scope": "Original raw_valid_candidates includes baseline plus proposal rows before baseline overlap removal; raw_unique_metric_new supplies the uncapped new-key count.",
        "all_nonempty_jobs_used_fixed_4096_attempts": True, "runtime_fallback_used": False,
        "logical_proposal_attempts": sum(int(r["attempts"]) for r in rows),
        "physical_proposal_attempts": sum(int(r["attempts"]) for r in rows if not boolean(r["identical_input_reused"])),
        "max_observed_depth": max(int(r["max_depth"]) for r in rows),
        "groups": groups, "execution": execution, "source_checks": checks,
        "paired_sha256": coverage["paired_sha256"], "auditor_sha256": digest(Path(__file__)),
        "scope": "Generation and existing coverage only; ranking/costs remain required. Final worker closure must additionally verify key-only retained-new uniqueness and baseline disjointness on all private payloads.",
    }
    with (ROOT / f"results/dn15/manager/search_{arm}_generation_review.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("arm", "all_checks_passed", "groups", "logical_proposal_attempts", "physical_proposal_attempts", "max_observed_depth")}))


if __name__ == "__main__":
    main()
