# Ranker design and training

The design, decisions and training plans for the spectrum/structure encoder belong here. These explain the choices;
the [ranker package README](../../ranker/README.md) documents the implementation and commands, and
[ranker results](../../results/ranker/README.md) record the measurements. Extra scorer plugins and their integration
are documented in the [rankers harness](../../rankers/README.md).

| Document | What it holds |
|---|---|
| [Class-2 ranker decisions](class2_ranker.md) | The architecture, questions, choices and dated amendments. Read before the original implementation plan. |
| [Class-2 implementation plan](class2_ranker_plan.md) | The original build sequence, with its supersession note pointing to subsequent review fixes. |
| [Tier-B hard negatives](ranker_tierb_negatives.md) | The retraining specification, evaluation rule and deliverables for `final30B`. Outcomes are in the ranker results. |

Task briefs and execution prompts are under [handoff/](../handoff/README.md), and the transition from the ranker to
the combined predictor is in [merges/](../merges/README.md).

[Knowledge map](../README.md)
