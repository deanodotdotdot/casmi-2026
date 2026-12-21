# Independent-agent startup

For an agent given an assignment by a manager. Read [POLICY.md](../../POLICY.md) first; the assignment supplies the
hypothesis, ownership, base and the evidence wanted back.

1. Confirm `pwd`, `git status` and the branch match the assignment, and read `build/lab/assignment.json` (owner, owned
   paths, base, champion, acceptance criteria, input root and stores). Ask about missing scope before conflicting work.
2. Run `python3 lab bootstrap` (or `--shared-env /path/to/main/.venv`) and use the interpreter it prints.
3. Run `lab check` and `lab doctor --code-only`. Do not make a stale hash pass by changing the champion or writing
   shared inputs.
4. Read the related findings and their scope, including `experiments/<name>.learning.json` when present. If assigned
   discovery, use the brief's permitted diagnostics and boundary to return an evidence-backed diagnosis. Follow
   [discovery and candidate selection](../workflows/experiment-rounds.md#discover-then-choose-one-candidate): record
   one candidate before its comparative dev read, or explain why no candidate is justified. A worker explicitly
   delegated selection can record the choice and continue within scope. Otherwise return the diagnosis to the manager.
5. Implement only the owned paths. `lab plan --experiment experiments/<name>.json` shows the graph and what it reuses;
   `lab run --experiment experiments/<name>.json` runs it (`--target STAGE` for a smaller run). Inputs and stores come
   from the assignment ([champion stages](../workflows/champion-stages.md)). Run one candidate; run the fallback only
   when its condition occurs.
6. Update optional learning metadata to describe the mechanism and population actually studied, related work,
   what changed and prerequisites for revisiting. Keep the four-part note's findings and limits precise. Include
   the candidate decision among the evidence files when one was selected.
7. Before pushing, run the test suite (POLICY.md, [before pushing](../../POLICY.md#before-pushing)). Commit, then close
   the assignment with `lab finish --outcome '…' --revisit '…' --evidence FILE` (repeatable `--evidence`) and commit
   the receipts it writes. Report the commits, the evidence and any shared-interface change the manager must make.
