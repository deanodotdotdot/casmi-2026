"""Render the fixed follow-up's numeric tables from its completed reading."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.class3_followups.run import RESULTS


def paired(x):
    return f"{x['delta']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"


def main():
    doc = json.loads((RESULTS / "readings.json").read_text())
    lines = ["# Class-3 follow-up tables", "", "Source: [readings.json](readings.json), produced by "
             "[run.py](../../rankers/class3_followups/run.py). Deltas use paired molecule bootstrap 95% intervals "
             "(4,000 draws, seed 20261107). Each candidate is compared independently with the frozen original channel.", "",
             "All panels are adaptive development evidence. Exact and radius-0.7 conditions use the recorded "
             "depth-1000 search; radius is a post-filter approximation. The original screen is part of all DEV; "
             "the additional panel is not independent confirmation. The full [novelty distributions](novelty.md) "
             "apply to every arm in the corresponding population.", ""]
    names = {"baseline": "Original channel", "mass_feasible": "Mass-compatible retrieval", "conjugate_exchange": "Conjugate exchange", "conjugate_core": "Conjugate + core"}
    for scope, conditions in doc["class3"].items():
        lines.extend([f"## {scope}", "", "| Condition / population | n | Method | MRR | Δ MRR vs original [95% CI] | Answer reached | Gained / lost |",
                      "|---|---:|---|---:|---|---:|---:|"])
        for cond, groups in conditions.items():
            for group, g in groups.items():
                if group not in {"all", "would-be 3"}:
                    continue
                for arm, x in g["arms"].items():
                    d = x["paired_mrr"]
                    lines.append(f"| {cond} / {group} | {g['n']} | {names[arm]} | {x['mrr']:.4f} | {paired(d)} | {x['reach']} | {d['gained']} / {d['lost']} |")
        lines.append("")
    lines.extend(["## Class-1/2 insertion costs", "", "The base ranks are the held-out fold predictions from gap-crossfit2, "
                  "which follows the v20 fitting recipe. No fit contains the molecule whose rank is read. "
                  "The 609-ID A/B universe has 480 class1_refs predictions. The groups overlap and must not be added together.", "",
                  "Pool answers remain visible for costs. The class-3 channel cannot rescue those answers; its insertions "
                  "can only shift their existing positions. These are channel-insertion effects on the frozen cross-fit, "
                  "not a rerun or refit of the entire pipeline.", "",
                  "| Group | n | Method | Pool MRR | With channel | Δ vs pool-only [95% CI] | Δ vs original channel [95% CI] | Insertion share |",
                  "|---|---:|---|---:|---:|---|---|---:|"])
    for group, g in doc["costs"].items():
        for arm, x in g["arms"].items():
            lines.append(f"| {group} | {g['n']} | {names[arm]} | {g['pool_only_mrr']:.4f} | {x['with_mrr']:.4f} | {paired(x['versus_pool_only'])} | {paired(x['versus_old_channel'])} | {x['insertion_share']:.1%} |")
    lines.extend(["", "No public-board score is projected. The repository's public-board noise floor is 0.03; "
                  "a smaller public-score difference would not establish that a candidate is better.", ""])
    (RESULTS / "tables.md").write_text("\n".join(lines))
    bins = ("[0, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 0.85)", "[0.85, 1.0]")
    lines = ["# Novelty of the follow-up populations", "", "Source: [readings.json](readings.json), computed from [novelty.csv](novelty.csv). "
             "nn_lib is the greatest Morgan-fingerprint Tanimoto to a visible library structure, excluding the benchmark answers and aliases. "
             "Every arm shares these populations and masks.", "",
             "| Scope | Condition | Population | n | Median | " + " | ".join(bins) + " |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope, conditions in doc["class3"].items():
        for cond, groups in conditions.items():
            for group, g in groups.items():
                n = g["nn_lib"]
                lines.append(f"| {scope} | {cond} | {group} | {n['n']} | {n['median']:.4f} | " + " | ".join(f"{n[b]:.2%}" for b in bins) + " |")
    (RESULTS / "novelty.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
