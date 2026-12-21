# Combining prediction methods

These documents explain how library search, the candidate ranker, documentation priors and tree reranking were
combined into one ranked submission. They contain proposals, experiment plans and dated decisions; they do not all
describe the current submitted model. This folder concerns prediction merging, not Git branch operations.

| Document | What it holds |
|---|---|
| [Final model and merge plan](final_model_and_merge_plan.md) | The transition from class-2 training to the combined predictor, with completion notes. |
| [Merge design](merge_design.md) | The original design discussion and the measurements needed to resolve it. |
| [Score-combination experiments](merge_experiments.md) | The planned candidate ordering and experiments comparing combination rules. |
| [Tier-B experiments](merge_tierb_experiments.md) | Coverage, crowding and ranking comparisons when tier-B candidates enter the lists. |
| [Build and submission brief](merge_build.md) | The decisions and implementation brief for the initial combined methods. |
| [Documentation prior](merge_prior.md) | Why and how documentation counts became a ranking prior. |
| [Fragmentation and tree reranking](merge_reranker.md) | The reranker build brief and its evaluation rule. |
| [Next-step discussion](merge_next_steps.md) | The options and explanations recorded after the initial merge experiments. |

Actual outcomes are in [merge results](../../results/merge/README.md), [tier-B results](../../results/merge/tierb/README.md)
and [Kaggle records](../../results/kaggle/README.md). Current scorer integration is documented in the
[rankers harness](../../rankers/README.md), and measurement caveats in [evaluation/](../evaluation/README.md).

[Knowledge map](../README.md)
