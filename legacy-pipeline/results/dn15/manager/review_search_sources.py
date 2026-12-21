"""Independently verify the closed search family's source lineage against Git."""
import hashlib
import json
import csv
import io
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
ARMS = ("posterior_annealing", "population_crossover", "disagreement_particles")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    worker = ROOT.with_name("mass-spec-dn15-search")
    folder = worker / "results/dn15/search"
    review = json.loads((ROOT / "results/dn15/manager/search_integration_review.json").read_text())
    commit = review["result_commit"]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(worker), *args])

    def sealed(name):
        path = folder / name
        relative = str(path.relative_to(worker))
        content = path.read_bytes()
        assert sha(git("show", f"{commit}:{relative}")) == sha(content)
        return json.loads(content), sha(content)

    lineage, lineage_sha = sealed("source_lineage.json")
    verification, verification_sha = sealed("verification.json")
    replay, replay_sha = sealed("real_job_determinism.json")
    assert replay["answer_file_opened"] is False and replay["processes"] == 3
    assert len(replay["jobs"]) == 3
    assert all(job["ordered_candidates_and_stats_identical"] for job in replay["jobs"])
    replay_scope = {"arm": "posterior_annealing", "jobs": len(replay["jobs"]),
                    "unique_molecules": len({job["molecule_id"] for job in replay["jobs"]}),
                    "conditions": sorted({job["condition"] for job in replay["jobs"]}),
                    "sha256": replay_sha, "scope": "First three completed nonempty Q1 jobs, chosen without labels; not a broad real-query replay study."}
    assert replay_scope["unique_molecules"] == 1
    assert verification["passed"] and verification["no_unexecuted_arms"]
    assert verification["source_lineage_sha256"] == lineage_sha
    assert verification["key_only_duplicate_new_candidates"] == 0
    assert verification["key_only_overlaps_with_baseline"] == 0
    assert set(verification["arms"]) == set(ARMS)
    assert lineage["no_retrospective_execution_pins_invented"]
    checks = []

    def snapshot(name, record):
        relative = "rankers/dn15_search/" + name
        blob = git("show", record["commit"] + ":" + relative)
        assert sha(blob) == record["sha256"]
        assert git("rev-parse", record["commit"] + ":" + relative).decode().strip() == record["git_blob"]
        subprocess.run(["git", "-C", str(worker), "merge-base", "--is-ancestor", record["commit"], commit], check=True)
        checks.append({"path": relative, "sha256": record["sha256"], "immutable_commit": record["commit"]})

    for name, record in lineage["current_helpers"].items():
        snapshot(name, record)
        assert sha((worker / "rankers/dn15_search" / name).read_bytes()) == record["sha256"]
    for arm in ARMS:
        execution, _ = sealed(arm + "_execution.json")
        coverage, _ = sealed(arm + "_coverage_read.json")
        ranking, _ = sealed(arm + "_ranking.json")
        rank_recovery, _ = sealed(arm + "_rank_path_recovery.json")
        read_recovery, _ = sealed(arm + "_read_path_recovery.json")
        actual_pins = {
            "generation": execution["source"],
            "coverage": {"evaluate.py": coverage["evaluation_source_sha256"]},
            "ranking": {"score.py": ranking["score_source_sha256"]},
            "ranking_path_resolver": {"recover.py": rank_recovery["wrapper_sha256"]},
            "selection_path_resolver": {"recover.py": read_recovery["wrapper_sha256"]},
        }
        assert set(lineage["actual_stage_pins"][arm]) == set(actual_pins) | {"report_and_helpers"}
        evidence = verification["arms"][arm]
        assert evidence["generation_jobs"] == 4901
        assert evidence["class3_rows"] == 4292 and evidence["cost_rows"] == 1549
        assert evidence["max_observed_depth"] > 1
        for stage, files in lineage["actual_stage_pins"][arm].items():
            if stage == "report_and_helpers":
                continue
            assert {name: record["recorded_stage_sha256"] for name, record in files.items()} == actual_pins[stage]
            for name, record in files.items():
                assert record["current_matches"]
                assert record["recorded_stage_sha256"] == record["immutable_git_snapshot"]["sha256"]
                assert lineage["current_helpers"][name]["sha256"] == record["recorded_stage_sha256"]
                snapshot(name, record["immutable_git_snapshot"])
        reporting = lineage["actual_stage_pins"][arm]["report_and_helpers"]
        report, report_sha = sealed(arm + "_report.json")
        first_report = git("show", reporting["first_committed_report_revision"] +
                           ":results/dn15/search/" + arm + "_report.json")
        assert sha(first_report) == report_sha, (arm, "Completed report changed after first commit")
        assert report["observed_proposals_per_seeded_job"] == [4096]
        paired_path = folder / (arm + "_paired.csv")
        paired_blob = git("show", commit + ":" + str(paired_path.relative_to(worker)))
        assert sha(paired_blob) == sha(paired_path.read_bytes())
        paired_rows = list(csv.DictReader(io.StringIO(paired_blob.decode())))
        assert len(paired_rows) == 4901
        assert sum(int(row["added"]) for row in paired_rows) == verification["key_only_equivalence_retained_new_counts"][arm]
        pin = reporting["recorded_report_execution_pin"]
        assert report.get("report_source_sha256") == pin
        if arm == "posterior_annealing":
            assert pin is None and reporting["pinned_report_git_snapshot"] is None
        else:
            assert pin and reporting["current_report_matches_runtime_pin"]
            snapshot("report.py", reporting["pinned_report_git_snapshot"])
        for name, expected in reporting["co_committed_helper_snapshot_sha256"].items():
            historical = git("show", reporting["first_committed_report_revision"] + ":rankers/dn15_search/" + name)
            assert sha(historical) == expected
    assert verification["arms"]["population_crossover"]["crossover_valid"] > 0
    assert verification["arms"]["disagreement_particles"]["resamples"] > 0
    output = {
        "utc": datetime.now(timezone.utc).isoformat(), "family": "search",
        "worker_head": review["worker_head"], "result_commit": commit,
        "source_lineage_sha256": lineage_sha, "verification_sha256": verification_sha,
        "all_source_and_archival_git_checks_passed": True, "source_checks": checks,
        "all_three_original_full_trials_verified": True,
        "key_only_equivalence_retained_new_counts": verification["key_only_equivalence_retained_new_counts"],
        "key_only_duplicate_new_candidates": 0, "key_only_overlaps_with_baseline": 0,
        "real_job_replay_scope": replay_scope,
        "provenance_limits": "Q1 report has no original execution-time hash; its co-committed source is archival evidence only. Full mutation trajectories were not retained. Three real-job replays cover one Q1 molecule across three conditions; deterministic fixtures cover all three algorithms. Source/input/RNG pins, actual mechanism counters and retained-key audits provide additional evidence.",
        "auditor_sha256": sha(Path(__file__).read_bytes()),
    }
    path = ROOT / "results/dn15/manager/search_source_review.json"
    with path.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"all_checks_passed": True, "source_checks": len(checks), "result_commit": commit}))


if __name__ == "__main__":
    main()
