# C3 novel30 — reflection

## Question and starting point

After the authorized round-10 mass-compatible candidate was submitted as Kaggle
entry 58079714, the user requested 30 more experiments emphasizing untried ideas.
Base `cd80baa` includes the completed round-11 research tools. The comparison is
round-10 mass-compatible retrieval with its frozen C3 model; class-1/2 costs use
held-out cross-fit predictions of the champion's recipe.

Read [round 11](c3-round11.md), the shipped reaction table, earlier graph-edit
implementations and experiment notes before selecting the
[30 fixed mechanisms](../c3_novel30/DECISIONS.md). Each adds one previously
untested transformation family to the existing candidates. Unlike round 11's
combined retrieval rule, it preserves every baseline candidate and provenance.

## Roles and coordination

One Codex orchestrator, no additional agents. The shared lab registry assigned
`c3-novel30` to `codex-c3`, with new code/results/test paths only and no ownership
overlap. All computation ran on the remote Linux box; multiprocessing used its
available CPUs and inference retained the numerical pin of four torch threads.
Shared inputs remained read-only and outputs stayed in the private worktree.

Claude's primary checkout was on `lab/window`, with new ranking results under
`results/rankers/wcal` and `wna` as the round progressed. It was not edited or
checked out, and its processes were not changed. The Kaggle operation was completed
and its lock released before these experiments. No new kernel was uploaded.

## Observations

All 30 experiments completed on 2,146 DEV molecules in each class-3 condition and
the 609-molecule cross-fit cost set. The
[full table](../c3_novel30/README.md), [paired intervals](../c3_novel30/tables.md),
[novelty strata](../c3_novel30/novelty.md) and
[verification](../c3_novel30/verification.json) preserve both gains and nulls.

Cyclopropanation, N-oxide edits and ether/thioether exchange have positive point
estimates in both conditions with no measured incremental cost. Each radius gain
comes from one improved molecule. They are small follow-up leads, not independently
confirmed improvements. Halogenation has the largest point gains and additional
reach but worsens some insertion-cost groups. Branch relocation produces many
structures and improves exact MRR while worsening radius MRR. Additional candidate
volume is not sufficient evidence of progress.

The [coverage diagnostic](../c3_novel30/coverage_diagnostic.json) is more important
for the requested class-3 focus: the union of mechanisms adds reach on 29 exact
and 15 radius DEV molecules, but **none** on the 1,010 harder would-be-3 molecules.
New candidates were added for 380/374 of those molecules under exact/radius;
their answer coverage and MRR remain unchanged for all 30 arms. This conclusion
is about the fixed retrieval and candidate budget tested here, not unlimited
application of these transformations. Some candidate lists hit the budget.

## Interpretation and next evidence

On the harder proxy, missing answer structures remain the observed bottleneck.
Changing the scorer alone cannot rank structures these lists never generated.
The next useful discovery should examine answer-free fragment/scaffold assembly
or a substantially broader structural source, with a clean, fixed coverage
comparison first. If pursuing the small leads here, use independent data or
leakage-clean fitting before selecting combinations. Do not interpret 30
unadjusted exploratory intervals as confirmation.

Keep the submitted mass-compatible variant. Preserve the 30 experiments on their
research branch; do not add production variants on these results. The user allowed
merging at discretion, and the hard-proxy null plus small selected effects do not
justify expanding shared serving code during Claude's concurrent work.

## Process findings

Synthetic examples and candidate-contract tests validated every mechanism before
reading. Regeneration reproduced baseline counts and reach on all 4,901 jobs.
Private per-job checkpoints and bounded query caches completed generation without
the previous round's worker failure. Ranking recomputed within-list features only
where candidates changed; unchanged-list predictions were verified against the
saved baseline.

The first reader expected an insertion-count diagnostic absent from the older
baseline CSV. It stopped before writing a comparative result; the corrected reader
leaves this unmeasured field missing. No candidate, label, score or selection rule
changed. The first full test run omitted the shared-input environment and failed
one input-dependent test; rerunning with the documented input root resolves it.
The two known missing-MoNA collection errors remain an environment limitation.

Keep the explicit input-root setting in test commands and retain result-schema
checks when reusing prior evidence. No new role or additional agent was needed.
