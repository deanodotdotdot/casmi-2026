"""Write concise experiment memories from the preserved round result objects."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rankers.class3_round10.generators import ARMS

RESULTS = ROOT / "results/c3_round10"
NAMES = {
    "mass_feasible": "Precursor-compatible relatives",
    "diverse_relatives": "Structurally diverse relatives",
    "fragment_preselection": "Fragment evidence before the cap",
    "conjugate_core": "Conjugation plus a core edit",
    "conjugate_exchange": "Exchange conjugate groups",
    "triple_core": "Three small edits",
    "positional_isomers": "Relocate terminal substituents",
    "backbone_homologation": "Internal chain and ring homologation",
    "heteroatom_exchange": "Exchange heteroatoms",
    "ring_topology": "Open or close carbon rings",
}
HYPOTHESES = {
    "mass_feasible": "References whose mass difference cannot produce the query waste the 20-relative budget.",
    "diverse_relatives": "Avoiding repetitive near-identical references covers more candidate structures.",
    "fragment_preselection": "Spectral fragment evidence can retain correct products that the lexicographic 300-candidate cap loses.",
    "conjugate_core": "A non-core conjugation combined with a small scaffold edit reaches modified conjugates.",
    "conjugate_exchange": "Removing one conjugate and adding another reaches previously inaccessible related conjugates.",
    "triple_core": "Three small transformations reach analogues beyond the single/pair limit.",
    "positional_isomers": "Same-mass positional isomers become reachable by relocating terminal OH, NH2 and methyl groups.",
    "backbone_homologation": "Internal methylene insertion/deletion reaches chain and ring homologues missed by terminal edits.",
    "heteroatom_exchange": "Aromatic CH/N and aliphatic O/NH replacements reach structures outside the existing transformation table.",
    "ring_topology": "Ring closure/opening reaches a topology that hydrogenation alone cannot produce.",
}
REVISIT = {
    "mass_feasible": "Read a fixed candidate on a larger DEV population with class-1/2 insertion costs, then check serving parity before any submission.",
    "diverse_relatives": "Revisit only with a reason to prefer diversity among mass-feasible relatives; generic structural diversity mostly exchanges hits.",
    "fragment_preselection": "Revisit when a stronger generator frequently exceeds the cap; this baseline loses only one radius answer there.",
    "conjugate_core": "Test ranking of these candidates, particularly would-be B, with a fixed extension model or frozen rule.",
    "conjugate_exchange": "Test ranking and train on these new conjugation paths; this is the most interesting new chemical route for the difficult proxy.",
    "triple_core": "Revisit with evidence that additional reached structures can survive the cap and score above existing candidates.",
    "positional_isomers": "Change candidate selection before expanding positional enumeration: two exact answers were lost through cap competition.",
    "backbone_homologation": "Test ranking of the extra homologues and a larger population with the same fixed rules.",
    "heteroatom_exchange": "Test a larger would-be-B population or a chemically justified new substitution class.",
    "ring_topology": "Revisit with evidence that appropriate spectral relatives exist for targets requiring ring topology changes.",
}


def interval(v):
    return f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"


def main():
    d = json.loads((RESULTS / "readings.json").read_text())
    rank = json.loads((RESULTS / "ranking.json").read_text())
    lines = [
        "# Ten new class-3 experiments, 6–7 November 2026", "",
        "All ten generator screens completed. The strongest candidate selects the first 20 spectral relatives whose precursor mass difference can be explained by an allowed edit, searching up to depth 1000. Its extra reach also improves the unchanged channel's MRR under both exact and radius hiding. These are adaptive DEV findings, not independent confirmation or Kaggle improvement claims.", "",
        "The [fixed decisions](DECISIONS.md) precede comparison. [Panel](panel.json): 600 DEV molecules, 200 in each would-be A/B/3 group, seed 20261106. All are evaluated as class 3. The balanced-panel mean differs from the full-DEV population mean. The champion is v20, whose pool-only class-3 reach is zero; the comparison below uses the stronger, unchanged class-3 generator. No final-slice scores or held-out confirmation panels were read.", "",
        "## Generation results", "",
        "Counts are molecules whose answer survives the 300-candidate cap, out of the same 600. The delta is the paired number gained minus lost. Uncapped reach, per-group results and descriptive bootstrap intervals are in [readings.json](readings.json); the complete rows are in [per_molecule.csv](per_molecule.csv).", "",
        "| Experiment | Exact hits | Net change | Radius 0.7 hits | Net change |", "|---|---:|---:|---:|---:|",
    ]
    for arm in ("baseline", *ARMS):
        x, r = [d["conditions"][c]["all"]["arms"][arm] for c in ("exact", "r0.7")]
        changes = [v["capped_reached_paired"]["gained"] - v["capped_reached_paired"]["lost"] for v in (x, r)]
        label = "Unchanged generator" if arm == "baseline" else f"[{NAMES[arm]}](../../experiments/c3r10-{arm.replace('_', '-')}.md)"
        lines.append(f"| {label} | {x['capped_hits']} | {changes[0]:+d} | {r['capped_hits']} | {changes[1]:+d} |")
    lines += ["", "The best generator gains 17 exact and 15 radius answers without losing a previously retained answer. Conjugate exchange gains 6/8; conjugation plus a core edit gains 8/5. Pure ring-topology edits add no reached answers. Diversity mainly trades answers; positional enumeration loses some old answers through cap competition. These are separate changes, not a tested combination.", "",
              "## Frozen-ranking follow-up", "",
              "The [selection rule and ranking settings](RANKING_DECISION.md) were recorded before this reading. No refitting: the existing channel model and edit priors, threshold 0.02, slots 2/5/10 and four torch threads. The expanded reference set supplies the true evidence of any generating relative beyond rank 100. [ranking.json](ranking.json) and [per-molecule scores](ranking_per_molecule.csv) contain the evidence.", "",
              "| Condition | Group | Baseline MRR | Candidate MRR | Paired difference [95% interval] |", "|---|---|---:|---:|---|" ]
    for c in ("exact", "r0.7"):
        for g in ("all", "would-be A", "would-be B", "would-be 3"):
            v = rank["conditions"][c][g]
            lines.append(f"| {c} | {g} | {v['baseline_mrr']:.4f} | {v['candidate_mrr']:.4f} | {interval(v)} |")
    lines += ["", "Inference is computed for both arms on the 130 molecule-conditions where either arm reaches an answer. The remaining 1,070 have MRR exactly zero because the answer is absent from both candidate sets; all 600 remain in each denominator. This cannot measure insertion frequency or class-1/2 costs. Exact pool windows for every ranked molecule contain at least 107 keys, supporting the slot calculation. Radius scoring uses the existing radius reader, not a new complete pool-serving implementation.", "",
              "The hard would-be-3 proxy improves by only one scored answer under each condition. Its intervals include zero. The strongest conclusion is an improved analogue-generation budget, not a solution to novel chemistry. The ten-arm selection makes the follow-up adaptive; the intervals are descriptive, unadjusted for selection/multiplicity. No board gain is projected, and differences below the repository's 0.03 public-board floor would not distinguish methods.", "",
              "## Novelty distributions for every reported set", "",
              "nn_lib is the maximum Morgan Tanimoto to the library left visible by that condition. All arms share these sets. Radius retrieval post-filters the depth-1000 spectral list and therefore inherits the finite-prefilter limitation described in the [panel receipt](panel.json).", "",
              "| Condition | Group | n | Median nn_lib | [0,.3) | [.3,.5) | [.5,.7) | [.7,.85) | [.85,1] |", "|---|---|---:|---:|---:|---:|---:|---:|---:|" ]
    bins = ["[0, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 0.85)", "[0.85, 1.0]"]
    for c in ("exact", "r0.7"):
        for g in ("all", "would-be A", "would-be B", "would-be 3"):
            n = d["conditions"][c][g]["nn_lib"]
            lines.append(f"| {c} | {g} | {n['n']} | {n['median']:.4f} | " + " | ".join(f"{100*n[b]:.2f}%" for b in bins) + " |")
    lines += ["", "## Validation and provenance", "",
              "The baseline reproduces the historical radius reader's candidate counts and MRR on all 1,200 paired molecule-conditions. One molecule's reach label differs under both conditions because this screen uses the exact canonical-tautomer judge instead of the old raw-InChIKey proxy; its MRR is unchanged. See [validation.json](validation.json).", "",
              "An input audit caught one non-serving fallback reference before interpreting results. The initial completed screen is preserved under [input_v0/](input_v0/); [INPUT_CORRECTION.md](INPUT_CORRECTION.md) records the correction. The official result is the corrected screen. No completed evidence was overwritten.", "",
              "Targeted validation: 36 passed, 1 skipped. Full available suite: 982 passed, 26 skipped; two collection errors arise from the raw MoNA archives absent in this checkout, using POLICY.md's `--continue-on-collection-errors` exception. Logs remain under `build/c3_round10/logs/`. No serving variant was registered, no Kaggle submission was made, and the champion was not changed.", "",
              "Code: `rankers/class3_round10/{generators,run,rank,report}.py`. Input hashes and the frozen IDs are in [panel.json](panel.json); screen source hashes and timing are in [run.json](run.json), and channel/model/probability pins are in [ranking.json](ranking.json). Derived candidates and probability tables are in this checkout's `build/c3_round10/`; common inputs were read from `/home/dean/mass-spec`. Commands use that checkout's `.venv/bin/python`, `-I`, and `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`.", "",
              "## Next decision", "",
              "Keep precursor-compatible retrieval as the leading development candidate. Next establish class-1/2 insertion costs and serving parity on a fixed larger DEV comparison. Conjugate exchange is the next chemical mechanism worth ranking, especially on the hard proxy. Do not combine the positive screens without measuring the combination: their added candidates compete for the same cap and output slots.", ""]
    (RESULTS / "README.md").write_text("\n".join(lines))
    for arm in ARMS:
        x, r = [d["conditions"][c]["all"]["arms"][arm] for c in ("exact", "r0.7")]
        text = f"# c3r10-{arm.replace('_', '-')}: {NAMES[arm]}\n\n## Hypothesis\n\n{HYPOTHESES[arm]}\n\n## Outcome\n\n"
        text += f"Retained answer reach on the fixed 600-molecule balanced DEV panel: exact {x['capped_hits']}/600 versus 60/600; radius 0.7 {r['capped_hits']}/600 versus 38/600. "
        text += f"Paired reach differences: exact {interval(x['capped_reached_paired'])}; radius {interval(r['capped_reached_paired'])}. "
        text += "These are generator-screen results, not MRR or board predictions. "
        if arm == "mass_feasible":
            text += "The predeclared follow-up also improves frozen-channel MRR; see the round report for both conditions and scope limits. "
        text += "All readings share the exact/radius nn_lib distributions in the linked report.\n\n## Evidence\n\n"
        text += "[Round, ranking and novelty distributions](../results/c3_round10/README.md); [fixed decisions](../results/c3_round10/DECISIONS.md); [numeric results](../results/c3_round10/readings.json); [paired rows](../results/c3_round10/per_molecule.csv). No final or confirmation slice was evaluated.\n\n## Revisit condition\n\n" + REVISIT[arm] + "\n"
        stem = ROOT / "experiments" / ("c3r10-" + arm.replace("_", "-"))
        stem.with_suffix(".md").write_text(text)
        learning = {"mechanisms": ["candidate-generation", arm.replace("_", "-")],
                    "populations": ["tier1-dev", "class3-exact", "class3-radius-0.7", "would-be-3-proxy"],
                    "regimes": ["generator-screen", "frozen-channel" if arm == "mass_feasible" else "no-ranking-fit"],
                    "related": ["experiments/c3-radius.md", "experiments/c3-isdbref.md", "results/rounds/c3-round10.md"],
                    "prerequisites": ["class1-class2-cost-reading" if arm == "mass_feasible" else "rank-generated-candidates"]}
        Path(str(stem) + ".learning.json").write_text(json.dumps(learning, indent=2) + "\n")


if __name__ == "__main__":
    main()
