"""Persist the opt-in mass-feasible class-3 development variant; never submit it."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASE = "merge_rerank_combined3_regroup_top300_poolstruct_t1"
VARIANT = BASE + "_class3_mass_feasible"
RULE = {"model": "class3/channel_c3.json", "slots": [2, 5, 10], "threshold": .02, "gate_library": False,
        "relatives": 20, "max_candidates": 300, "pairs": True, "relative_selection": "mass_feasible", "analogue_depth": 1000}


def main():
    path = ROOT / "predict/merge_params.json"
    params = json.loads(path.read_text())
    variant = copy.deepcopy(params["variants"][BASE])
    variant["rerank"]["class3"] = RULE
    variant["submission"] = ("Development candidate: v20 plus the mass-feasible class-3 channel, 20 precursor-compatible relatives from depth 1000, "
                             "300 candidates, frozen channel_c3 model, slots 2/5/10 at P >= 0.02. Evidence: results/c3_followups/README.md. "
                             "Persisted at the user's request; no Kaggle score for this variant.")
    existing = params["variants"].get(VARIANT)
    if existing is not None and existing != variant:
        raise ValueError("variant already exists with different settings")
    # Keep the child next to its base, preserving other registrations' ordering.
    variants = {}
    for name, block in params["variants"].items():
        if name == VARIANT:
            continue
        variants[name] = block
        if name == BASE:
            variants[VARIANT] = variant
    params["variants"] = variants
    path.write_text(json.dumps(params, indent=2) + "\n")
    recipe = {"format": "class3-development-candidate-1", "method": VARIANT, "base_method": BASE,
              "class3": RULE, "status": "persisted development candidate", "champion_changed": False,
              "source_experiment": "experiments/c3r10-mass-feasible.md", "follow_up": "results/c3_followups/README.md",
              "reproduce": ["rankers/class3_followups/run.py prepare", "rankers/class3_followups/run.py generate",
                            "rankers/class3_followups/run.py rank", "rankers/class3_followups/run.py read"]}
    (Path(__file__).parent / "mass_feasible.json").write_text(json.dumps(recipe, indent=2) + "\n")
    print(VARIANT)


if __name__ == "__main__":
    main()
