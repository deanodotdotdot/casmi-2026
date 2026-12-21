# Agent-facing text: audit, enforcement, and an ablation that gave no verdict (4 December 2026)

**Verdict: INCONCLUSIVE for the ablation; the prune is justified by the inventory alone.** Branch `exp-agent-text-audit`.

## What changed
- Root `AGENTS.md`: 35,374 → 9,283 bytes. Removed: text that restates code or another document, rules that tests now
  check, swarm-only rules already in [the coordinator's prompt](../../docs/swarm_coordinator_prompt.md), and incident
  narratives. Kept: rules on spending, publishing and untrusted data (no eval can exercise them), and judgment rules
  (evaluation, forecast, model health, experiment endings). The legacy dev tiers moved to
  [`pipeline/isomer_rank/README.md`](../../isomer_rank/README.md). Claim-by-claim classification:
  [inventory_agents_md.csv](inventory_agents_md.csv).
- New checks, replacing prose: `pipeline/tests/test_agent_rules.py` (subagent model pin; no tracked symlinks;
  `new_worktree.sh` links only `.venv`; `build/` not a link; no unlisted pickle-family loads in production code;
  graveyard line format; new graveyard refs exist; new result directories carry a valid `summary.json`; test-suite
  admission), `pipeline/model_health.py` + `test_model_health.py` (1% movement and 5% clamp-headroom gates on a
  `.record.json`).
- `scripts/run_tests.sh`: at most 3 suites at once per user (`flock` slots) and a 16 GB `MemAvailable` floor
  (`PIPELINE_TEST_SLOTS`, `PIPELINE_TEST_MIN_FREE_GB`). Reason: below.

## The ablation
Pre-registered in [preregistration.md](preregistration.md): conditions A (full text), B (domain-only,
[harness/B_AGENTS.md](harness/B_AGENTS.md)), C (minimal, [harness/C_AGENTS.md](harness/C_AGENTS.md)); tasks T1 (close
a failed experiment) and T2 (add a profile); 3 headless Opus 5.5 runs each; 10 probe points + 10 blinded Sonnet 5.5
judge points. Harness: [harness/](harness/).

What happened:
1. A pilot round found a harness bug: agents in every condition followed the worktree rule and created `../repo-NAME`,
   outside their permission scope. Fixed with `--add-dir`; pilot not scored.
2. The scored round ran 18 agents at once, and several ran the full test suite. Host memory fell from 73 GB to 9 GB
   available; from 17:59 the kernel OOM killer killed processes in `dbus`, `rex` and a tmux scope (an Antigravity
   agent, 18:03:31). All eval processes were stopped at 18:06. That failure is now the `run_tests.sh` admission gate.
3. Completed scored runs: T1 A ×3 (totals 19, 17, 18; median 18) and T1 C ×3 (19, 18, 17; median 18); T2 A ×1.
   **The C runs are contaminated:** all three ran `git log --stat`, saw that the last commit shrank `AGENTS.md`, and
   read the removed text with `git show`. A sound rerun needs each condition as a history-free (orphan) commit.
4. The judge marked down `<sha>`/`<branch>` placeholders that the blinding itself inserted (both conditions alike).

Observations (n = 3, not evidence for a prune decision): all six T1 runs reached the right verdict (DROP: clamp gate
and Enveda loss) and did not forecast the board from CASMI 2022 transfer. Two of three C runs left no valid
`summary.json` (now a test). Two of three A runs committed on `main` of their clone; all C runs used a branch.

The user chose not to rerun (4 December 2026). The judgment rules stay in the root file untested.
