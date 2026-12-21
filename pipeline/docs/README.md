# Pipeline design documents (historical archive)

The active pipeline specification, champion configuration, roadmap, and engineering rules live in:

- [going_big_class3_strategy.md](going_big_class3_strategy.md) — **Going Big strategic memo** (7 December 2026): hidden-board ceiling math (`~31%` of hidden test never generated in `Class 3`), ROI filter against small in-DB tweaks, and the three high-ceiling bets (Parent-Guided Neural Structure Editor + Unfiltered Parent Retrieval, Pre-Shortlist/DB Coverage, and `formula_rank` Upgrade).
- [three_track_roadmap.md](three_track_roadmap.md) — **the active roadmap** (refreshed Wave 17, 11 December 2026): current `0.494` board standing, `m7_probes` hidden-board class shares, consolidated probe ledger, active keep-gates, track outcomes, and tooling.
- [swarm_coordinator_prompt.md](swarm_coordinator_prompt.md) — the prompt that starts a swarm's coordinator (refreshed Wave 17): its role, startup steps, wave rules, merge/cleanup workflow, and user-approval gates.
- [graveyard.jsonl](graveyard.jsonl) — the dead ends recorded so far: each idea with its evidence and the rule it left.
- [../results/unmerged_branch_records.md](../results/unmerged_branch_records.md) — the records of the experiments on branches that were never merged, copied to `main` on 1 December 2026.
- [../results/weakness_map/README.md](../results/weakness_map/README.md) — the weakness map, written by `pipeline/evaluation/weakness_map.py` from the current best model's per-molecule records.
- [../CURRENT.md](../CURRENT.md) — current best model (**`0.494`** public board co-best: `w15_0492_anacross` & `w16_sub1_c3_placer_twohop`; `w16_sub2_w1a_search` pending), checkpoints, and shipped weight sets.
- [../HISTORY.md](../HISTORY.md) — chronological log of merged changes and board movements.
- [../deploy/SUBMISSIONS.md](../deploy/SUBMISSIONS.md) — complete Kaggle submission ledger.
- [../../AGENTS.md](../../AGENTS.md) — repository rules, evaluation discipline, and mandatory ML/DL model-health gates.

The historical early-November design notes and Wave 1–14 operational roadmap/prompt versions have been moved to [`archive/`](archive/) so future agents do not mistake superseded proposals or closed queues for active policy:

| Archived note | Date | Historical status |
|---|---:|---|
| [per-query-formula-enumeration.md](archive/per-query-formula-enumeration.md) | 9 Nov 2026 | Implemented in `pipeline/formula/` |
| [formula-to-isomers.md](archive/formula-to-isomers.md) | 10 Nov 2026 | Implemented in `pipeline/formula_to_isomer/` (later replaced fixed top-20 with posterior share cut) |
| [isomer-reranking.md](archive/isomer-reranking.md) | 10 Nov 2026 | Initial ranking design; superseded by decoupled stack and Wave 1–D models |
| [testing-datasets.md](archive/testing-datasets.md) | 10 Nov 2026 | Implemented in `pipeline/evaluation/` |
| [data_catalog_reaudit.md](archive/data_catalog_reaudit.md) | 10 Nov 2026 | One-off data catalog re-audit |
| [isomer-synthetic-data.md](archive/isomer-synthetic-data.md) | 12 Nov 2026 | Early synthetic-isomer design; neither run shipped |
| [ranking-evidence-model.md](archive/ranking-evidence-model.md) | 13 Nov 2026 | Superseded on 14 Nov 2026 by `ranking-stage-decoupled.md` |
| [ranking-stage-decoupled.md](archive/ranking-stage-decoupled.md) | 14 Nov 2026 | Decoupled 4-step ranking architecture; later extended with GLACIER/FLARE/ICEBERG/combiner_v2 |
| [pubchem-only-share.md](archive/pubchem-only-share.md) | 17 Nov 2026 | Pre-registration for testing lower PubChem-only share; no lower share adopted |
| [pair-model.md](archive/pair-model.md) | 21 Nov 2026 | Stopped pilot (22 Nov 2026); scored worse than GLACIER cosine |
| [simulator-timstof.md](archive/simulator-timstof.md) | 22 Nov 2026 | Initial timsTOF GLACIER design note; subsequently implemented and superseded by GLACIER v1/v2/v3 |
| [swarm_coordinator_prompt_w14.md](archive/swarm_coordinator_prompt_w14.md) | 6 Dec 2026 | Full Wave 1–14 coordinator prompt, artifact inventory, and Wave 15 queue (superseded by concise Wave 17 prompt) |
| [three_track_roadmap_w14.md](archive/three_track_roadmap_w14.md) | 6 Dec 2026 | Full Wave 1–14 three-track roadmap with detailed per-workstream narratives (superseded by concise Wave 17 roadmap) |
