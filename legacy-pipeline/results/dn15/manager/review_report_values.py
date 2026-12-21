"""Compare worker JSON score/cost summaries with the independent per-row ledger."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    assert math.isfinite(float(actual)) and abs(actual-expected) < 1e-12, (actual, expected)


def views(family, data):
    """Return full/alias score views, full/alias costs, and paired-field names."""
    if family == "formula":
        alias = data["encoder_alias_clean_subset"]
        return data["scores"], alias["scores"], data["costs"], alias["costs"], "comparison", "comparison", "versus_pool_only"
    if family == "learned":
        alias = data["encoder_exposure"]
        return data["conditions"], alias["conditions"], data["costs"], alias["costs"], "paired", "paired", "versus_pool"
    if family == "search":
        return data["class3"]["all_dev"], data["class3"]["historical_encoder_alias_clean"], data["costs"]["all_dev"], data["costs"]["historical_encoder_alias_clean"], "mrr_delta", "delta", "delta_pool"
    alias = data["encoder_alias_clean_subset" if family == "assembly" else "conservative_alias_clean_subset"]
    return data["class3"], alias["class3"], data["costs"], alias["costs"], "paired", "paired" if family == "assembly" else "incremental", "versus_pool"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worktrees", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    if args.final:
        assert not args.worktrees and summary["complete"] == 15
    checked, pending = [], []
    for row in summary["rows"]:
        family, arm = row["family"], row["arm"]
        root = ROOT.with_name("mass-spec-dn15-" + family) if args.worktrees else ROOT
        relative = f"results/dn15/{family}/"
        relative += (f"{arm}/scores.json" if family in ("assembly", "spectra") else
                     f"{arm}/result.json" if family == "formula" else
                     f"{arm}_readings.json" if family == "learned" else f"{arm}_report.json")
        path = root / relative
        if row["status"] != "complete" or not path.exists():
            pending.append({"arm": arm, "reason": "trial or descriptive report not complete"})
            continue
        data = json.loads(path.read_text())
        full, alias, costs, alias_costs, pair_key, cost_key, pool_key = views(family, data)
        comparisons = 0
        for condition, groups in row["metrics"].items():
            for group, expected in groups.items():
                reported = full[condition][group]
                screened = alias[condition][group]
                assert reported["n"] == expected["n"]
                assert screened["n"] == expected["alias_subset_n"]
                score = reported["score"] if family == "learned" else reported
                screened_score = screened["score"] if family == "learned" else screened
                close(score["mrr"], expected["mrr"])
                close(score[pair_key]["delta"], expected["delta_mrr"])
                close(screened_score["mrr"], expected["alias_subset_mrr"])
                close(screened_score[pair_key]["delta"], expected["alias_subset_delta_mrr"])
                assert score[pair_key]["gained"] == expected["newly_reached_with_nonzero_rr"] + expected["previously_reached_score_gains"]
                assert score[pair_key]["lost"] == expected["previously_reached_score_losses"]
                for item in (score[pair_key], screened_score[pair_key]):
                    lo, hi = item["ci95"]
                    assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
                if family in ("learned", "search", "formula"):
                    coverage = data["coverage"][condition][group] if family == "formula" else reported
                    for name in ("raw_reach", "capped_reach"):
                        assert coverage[name] == expected[name]
                comparisons += 1
        for group, expected in row["costs"].items():
            reported, screened = costs[group], alias_costs[group]
            assert reported["n"] == expected["n"] and screened["n"] == expected["alias_subset_n"]
            close(reported[cost_key]["delta"], expected["delta_mrr"])
            close(reported[pool_key]["delta"], expected["delta_pool_mrr"])
            close(screened[cost_key]["delta"], expected["alias_subset_delta_mrr"])
        record = {"family": family, "arm": arm, "report": relative, "report_sha256": sha(path),
                  "full_and_alias_score_population_comparisons": comparisons, "separate_cost_groups": len(costs),
                  "full_score_gain_loss_counts_match": True, "reported_means_denominators_and_deltas_match_independent_rows": True,
                  "interval_scope": "Finite ordered endpoints checked; bootstrap intervals are not recomputed here and remain exploratory/unadjusted."}
        if args.final:
            integration = json.loads((ROOT / f"results/dn15/manager/{family}_integration_review.json").read_text())
            commit = integration["result_commit"]
            blob = subprocess.check_output(["git", "-C", str(ROOT), "show", commit + ":" + relative])
            assert hashlib.sha256(blob).hexdigest() == sha(path)
            record["immutable_result_commit"] = commit
        checked.append(record)
    if args.final:
        assert len(checked) == 15 and not pending
    output = {"utc": datetime.now(timezone.utc).isoformat(), "summary_sha256": sha(args.summary),
              "auditor_sha256": sha(Path(__file__)), "all_available_report_checks_passed": True,
              "checked_count": len(checked), "pending": pending, "reports": checked}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"checked": len(checked), "pending": pending, "all_checks_passed": True}))


if __name__ == "__main__":
    main()
