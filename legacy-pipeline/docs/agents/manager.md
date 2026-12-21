# Manager startup

For sessions that run several agents in parallel. Read [POLICY.md](../../POLICY.md) first and give every agent that
link, pinned to the assignment's base revision. A single agent working alone does not need this procedure.

1. Inspect `git status`, the branch and `champion.json`; establish the base before updating the checkout and keep
   unrelated changes. `lab status` shows registered work and overlapping ownership (the registry is local to this
   clone).
2. Run `lab check` and `lab doctor --code-only`. The full `lab doctor` verifies the champion's data pins and passes
   only where the pinned artifacts are present ([pipeline stages](../workflows/pipeline-stages.md#the-champion-graph-on-the-remote)).
3. For an experimental round, use [adaptive experiment rounds](../workflows/experiment-rounds.md): read the previous
   reflection, retrieve related findings, and state what changed before repeating a mechanism. Start a round record
   from its template. Choose roles by the information needed and identify which assignments depend on others.
   When the mechanism is unclear, brief a bounded discovery phase before choosing the candidate; name whether you
   or the worker selects it. A known candidate can skip discovery.
4. Give each hypothesis disjoint ownership. Either queue it and launch the claimed task:
   ```sh
   .venv/bin/python lab tasks add fragment-study --recipe champion-training \
     --hypothesis 'The proposed fragment feature improves the declared dev groups.' \
     --owns predict/scorers/fragment_study.py --owns tests/test_fragment_study.py \
     --stage features --stage fit --stage evaluate \
     --accept 'Scorer contracts pass; paired comparison on every required dev group.'
   .venv/bin/python lab tasks claim fragment-study --owner fragment-agent
   .venv/bin/python lab new fragment-study --task fragment-study --claim TOKEN_FROM_CLAIM
   ```
   or create the worktree directly with `lab new NAME --owner OWNER --hypothesis TEXT --owns PATH`. `lab new` creates
   the worktree, staged config, note and private `build/lab/`; it does not start agents or experiments.
   Optional `--learning FILE` pins mechanism/scope tags and prior-work context. Include the experiment's learning
   sidecar and decision-record paths in ownership when the worker will write them.
5. Start each agent with `scripts/agents.py start NAME --agent claude|codex --cpus N --prompt FILE`: a tmux session
   `agent-NAME` in the worktree, pinned with `taskset` to N CPUs no other live agent holds (split the 32 CPUs between
   the agents; every default inside then fills that share). The prompt file states the hypothesis, owned paths, the
   evidence you need back and the fallback condition; the launcher prepends the worktree, assignment and policy links.
   Arguments after `--` go to the agent (for unattended runs, `--dangerously-skip-permissions` for claude or
   `--dangerously-bypass-approvals-and-sandbox` for codex). `scripts/agents.py list` and `stop NAME` manage them;
   output is logged to the worktree's `build/lab/agent.log`. Keep shared interfaces, policy, suites and champion
   changes for yourself.
6. Compare candidates against the same pinned baseline and suite, reading the actual result manifests. The champion
   is our best-scoring Kaggle submission ([POLICY.md](../../POLICY.md)): a submission that beats it becomes the
   champion, recorded in its own commit; the suites' promotion check and the
   [raw competition judge](../evaluation/competition-judge.md) are evidence, not gates. A Kaggle submission needs only
   [POLICY.md's submission gate](../../POLICY.md#before-a-kaggle-submission). Brief agents with the checks the decision
   needs and no others. Completion and selection are separate decisions.
7. Review patches against the acceptance criteria, integrate, and run the test suite on the integrated tree before
   pushing. Record a champion change in its own commit. Agents close assignments with `lab finish`; release an interrupted
   claim (`lab tasks release`) before reassigning it.
8. Finish the round record: observations and evidence, suspected bottleneck and uncertainty, what to keep/change
   in roles or workflow, and evidence wanted next. Preserve useful nulls and revisit prerequisites. Stopping a line
   of work or keeping the same team is a valid decision. Link this reflection in the next round's briefs.
