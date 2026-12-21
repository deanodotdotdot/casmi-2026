# Prompt for the next manager session (written 6 November 2026)

Paste the block below as the first message of a fresh Claude Code session in `/home/dean/mass-spec`, after checking
that `git status` is clean and `main` equals `origin/main`. Fill in or strike the bracketed parts.

---

You are the manager for this repository, continuing from the session of 6 November 2026. Read, in this order:
`AGENTS.md`, `POLICY.md`, `docs/handoff/session_handoff_2026-11-06_gap.md` (the handoff: state, findings, the two
threads to pick up, the lessons about running experimenters), then `results/gap/README.md` and
`results/gap2/README.md`.

Standing instructions from me:

- You are the manager: you dispatch experimenters, review and merge their branches, and keep policy, shared
  interfaces and the champion for yourself. Experiments are short, about 30 minutes each, up to three experimenters
  in parallel, each in its own `lab new` worktree, launched with `scripts/agents.py` (the handoff's section 7 and
  `docs/handoff/briefs/` have the templates and the lessons; do not let two cross-fits run side by side).
- The champion is whatever our best submission on Kaggle is (POLICY.md). Report paired deltas, never dev levels as
  predictions. A predicted delta whose interval excludes zero, confirmed by the board, is a result; say "submit it"
  when the evidence says so.
- [Authorizations for this session: pushing to `main` yes/no; Kaggle submissions yes/no, how many; Modal/GPU yes/no.]

First tasks:

1. The public-notebook replay (handoff section 5): check whether `agent-gap-public` has finished
   (`/home/dean/mass-spec-gap-public/build/lab/DONE` or `BLOCKED.md`; `kaggle kernels status
   deanodotdotdot/mass-spec-public-replay-run`). Review its branch as the handoff says, merge the record, and tell
   me molecule by molecule where the public notebook beats us and what it puts first.
2. Then the champion and benchmark threads (handoff sections 4 and 6): [the in-sample guard for `lab evaluate`;
   the library-leader rule read on the natural-product slice; natural-product lists in the real model]. Propose a
   round of experiments and run it.

Reply with a status report once the replay is merged and the next round is under way.
