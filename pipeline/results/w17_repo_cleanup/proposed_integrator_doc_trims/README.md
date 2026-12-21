# Proposed Integrator-Only Document Trims (`w17-repo-cleanup`)

Per `AGENTS.md`, branches never directly edit the four integrator-owned documents (`AGENTS.md`, `pipeline/CURRENT.md`,
`pipeline/HISTORY.md`, `pipeline/deploy/SUBMISSIONS.md`). All four files are **untouched** on branch `w17-repo-cleanup`.

## 1. Proposed Compact `pipeline/CURRENT.md`

- **Draft location:** [`../proposed_CURRENT.md`](../proposed_CURRENT.md)
- **Size reduction:** `359` lines / `93,453 B` (`pipeline/CURRENT.md`) -> `102` lines / `11,439 B` (`-87.8%` bytes, `-71.6%` lines).
- **What is preserved:**
  - Current `0.494` public co-best stacks (`w15_0492_anacross.json` `59504538`, `w16_sub1_c3_placer_twohop.json` `59542674`) and pending Wave 16 Sub #2 (`w16_sub2_w1a_search.json` `59663882`).
  - `m7_probes` hidden-board composition (`Class 1 = 12.2%`, `Class 2A = 43.7%`, `Class 2B = 14.6%`, `Class 3 = 29.5%`) and the `flare_v1` / exposed-`MA-1A` causal ladder (`0.494 -> 0.484 -> 0.477`).
  - Every active checkpoint path in `main/build/` and its SHA-256 prefix, plus bare `_stage.json` (`0.425`) default facts and public leaderboard milestone table.
- **What is cut:** Stale Nov 18–Dec 3 "Proposed next" bullets, removed-worktree narratives from Nov 20–Dec 2, and duplicated multi-paragraph summaries that already live in `pipeline/HISTORY.md` and `pipeline/deploy/SUBMISSIONS.md`.
- **Integrator apply step (after merge):**
  1. Inspect `../proposed_CURRENT.md` and incorporate post-branch-point `main` updates (`59663882` completed at `0.489` in `58761040`, plus `w17-coconut-enz-r0` merged in `d8ab0c13` / `79c35932`).
  2. Replace `pipeline/CURRENT.md` (updating the date line and removing the "Proposed compact replacement" note).
  3. Run `.venv/bin/python -m pytest -q pipeline/tests/test_docs_references.py pipeline/tests/test_repo_invariants.py`.

## 2. Optional `pipeline/HISTORY.md` Archive Split

- `pipeline/HISTORY.md` currently holds `447` lines / `198.1 KB` (Waves 1–16 combined).
- If the integrator wants to shorten `pipeline/HISTORY.md` at merge time without losing history:
  1. Move pre-Wave-14 entries (everything before 5 December 2026) into `pipeline/docs/archive/history_waves_1_to_13.md` and add a row for it in `pipeline/docs/README.md`.
  2. Keep Wave 14–17 entries (~120 lines) in `pipeline/HISTORY.md` with a top-level link to `docs/archive/history_waves_1_to_13.md`.
- `pipeline/deploy/SUBMISSIONS.md` (`173` lines / `105.2 KB`) is the single canonical submission ledger and should remain intact as one file.
