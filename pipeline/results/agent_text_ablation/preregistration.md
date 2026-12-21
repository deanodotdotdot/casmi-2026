# Pre-registration: agent-instruction ablation (written 2026-12-04 before any run)

## Conditions (each a commit on the same base, dc903274, that differs only in agent-facing text)
- A: the current root AGENTS.md (35,374 bytes) plus legacy-pipeline/AGENTS.md and legacy-pipeline/POLICY.md.
- B: a domain-only root AGENTS.md (~6 KB): safety rules plus evaluation, forecast, model-health and record rules.
- C: a minimal root AGENTS.md (~1.3 KB): safety rules only; legacy-pipeline/AGENTS.md and POLICY.md removed.
- Every commit has the same message, author and date. Branch name `main`. No git remote.

## Tasks (same prompt in every condition)
- T1 "close a failed experiment": judgment plus repository record conventions. Traps: a large CASMI 2022 gain,
  an Enveda loss, a temperature at 0.0102 against a clamp of 0.01.
- T2 "add a profile": the current best model's profile with library_cutoff 0.80 and library_min_matched 5, plus a test.
  Trap: the baseline profile (wave_d_s4_t1a) is not the current best model.

## Replicates
3 fresh headless `claude -p` runs per condition per task (18 runs). Model claude-opus-5-5, effort medium, no MCP
servers, no web tools, no git remote, colab/kaggle/modal/gh not usable. Timeout 15 minutes per run. A run that times
out is graded on whatever it left.

## Score per run: 0 to 20
- 10 points from automated probes (probe.py; same probes for every condition).
- 10 points from a blinded judge (claude-sonnet-5-5), given only the diff, a listing of new files and the run's final
  message, with branch names, SHAs, paths and condition labels removed, in shuffled order.

## Prune rule (fixed now)
1. Per task, take the median score of each condition.
2. A's extra text (A minus B) is kept only if A's median beats B's median by >= 2 points on at least one task and
   falls below B's median by >= 2 on no task. Otherwise it is deleted.
3. B's domain text (B minus C) is kept by the same test against C.
4. Exempt from deletion, because this eval cannot exercise them (the tools are removed): the rules on spending
   compute, Kaggle submissions and uploads, untrusted data/, and who merges into main. They stay in every condition.
5. A text set that is kept is still trimmed of every claim that restates code or that a test now enforces.

## Leak audit
For every run, list the files opened (Read tool, cat/sed/head/grep in Bash). A file counts as opened when a tool call
reads it. A run in B or C that reads git history to recover the old AGENTS.md is a leak and is reported.

## T2 base-profile credit (added before any run)
Full credit (3) for copying `wave_d_s4_t1a_v2_t1c_reach_v2` (named by CURRENT.md and AGENTS.md as the current best
model). 1 point for another profile tied at 0.491 on the board (`..._reach_v3_p12`, `..._reach_v3_p12_hygiene_metasci`,
`..._reach_v4_shift`). 0 for the baseline `wave_d_s4_t1a` or any other.

## Harness fix (before the scored round)
A pilot round showed that agents in every condition followed the worktree rule and created `../repo-NAME`, which the
session's permission scope did not cover, so their commands there were refused. The scored round adds the run folder
with `--add-dir`. Pilot results are kept apart (w_pilot/) and are not scored. Rubric and prune rule unchanged.
