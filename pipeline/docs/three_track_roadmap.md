# Three-track roadmap

*Refreshed for Wave 17 (11 December 2026). Holds no live state: read commits, worktrees, disk, and Colab balance from
the tools in [section 7](#7-how-to-run-and-judge-an-experiment), and the current best model from
[CURRENT.md](../CURRENT.md). The full Wave 1–14 history and per-workstream narrative is archived at
[archive/three_track_roadmap_w14.md](archive/three_track_roadmap_w14.md).*

## 1. Summary

- **Task & constraints.** Kaggle code competition `enveda-CASMI26-molecule-id-mass-spectra` (~400 hidden timsTOF
  natural-product molecules; 25 guesses each; MRR@25 on 14-char InChIKey `competition_key`; 9 h `2× T4` cap; 5
  submissions/day). Public board scores ~125 molecules; differences under `0.03` are noise ([AGENTS.md](../../AGENTS.md)).
- **Current standing.** Public board co-best is **`0.494`**, shared by Wave 15 clean `0.492` + 2-seed `F7-AnaCross`
  ([`w15_0492_anacross.json`](../profiles/w15_0492_anacross.json), submission `59504538`) and Wave 16 Sub #1 `C3Placer`
  + live 2-hop ([`w16_sub1_c3_placer_twohop.json`](../profiles/w16_sub1_c3_placer_twohop.json), submission `59542674`).
  Wave 16 Sub #2 live `W1-A v2` search + adaptive routing ([`w16_sub2_w1a_search.json`](../profiles/w16_sub2_w1a_search.json),
  submission `59663882`) is the latest submitted candidate. The frozen cube/evaluation baseline remains `wave_d_s4_t1a`
  (`0.486`, `59224763`).
- **What the probes proved (`m7_probes`, Grade A).** Solving jointly across the 30 Nov–1 Dec and 8 Dec zero-noise Kaggle
  probes pins the hidden-board composition ([`w16_probe_calibration/README.md`](../results/w16_probe_calibration/README.md)):
  - **`Class 1` (library twins):** `12.2%` (`[10.0%, 13.1%]`); promoted Rank 1 contributes `0.094` (`19%` of score).
  - **`Class 2A` (annotated NP in DB):** `43.7%` (`[41.4%, 46.6%]`); non-promoted annotated DB contributes `0.347` (`70%` of score).
  - **`Class 2B` (unannotated PubChem-only in DB):** `14.6%` (`[12.3%, 15.5%]`); contributes `0.053` (`11%` of score).
  - **`Class 3` (outside our 93M index):** `29.5%` (`[28.4%, 32.1%]`); existing 1-hop + 2-hop pool holds `0.025` standalone MRR.
  - Pre-shortlist burial (`K=200` rescue) is `0.000` (`59517049`) and permanently closed. Wrong formula is `<= 6%`.
- **Strategic focus.** See [going_big_class3_strategy.md](going_big_class3_strategy.md): protect `Class 2A` Rank 1
  (`H_top1 == 0.0000` / `rank23_strict`), improve `Class 2A` non-promoted neural ranking (`70%` of score), and expand
  novel-scaffold `Class 3` generation/search (`29.5%` of board).

## 2. How sure we are (evidence grades)

| Grade | Meaning |
|---|---|
| **A** | Measured larger than instrument noise: board move `>= 0.03`, probe `> 2 SE` from alternative, or local paired 95% CI excluding zero. |
| **B** | Measured inside noise, or inferred from a measurement. Treat as direction, not proof. |
| **C** | Reported by another team without local reproduction (e.g., public notebooks reporting parent-spectrum Rank-1 overwrite losing `-0.002` and uncalibrated de-novo merge losing `-0.003`; see [graveyard.jsonl](graveyard.jsonl)). |

Development folds hold known structures only; forecast the board from `enveda_0_4`, `timsbench`, and `m7_probes`-weighted
`boardsim_ac dev_2_3`, never from Orbitrap CASMI 2022 transfer ([forecast.md](../results/evaluation/board_moves/forecast.md)).

## 3. Consolidated Kaggle probe ledger

All probes ran an unchanged shipped stack and altered only which candidates were emitted (none is a ranking; full
records in [board_probes/README.md](../results/board_probes/README.md), [w14_new_probes/README.md](../results/w14_new_probes/README.md),
and [w16_probe_calibration/README.md](../results/w16_probe_calibration/README.md)).

| Probe (submission) | Base stack | Score | What it pinned | Grade |
|---|---|---:|---|---|
| `first-only` (`59141373`) | `wave_d_s4` (`0.482`) | `0.433` | 43.3% answered at Place 1. | A |
| `tail-shuffle` (`59141374`) | `wave_d_s4` (`0.482`) | `0.451` | ~15.3% answered at Places 2–25 (~58.6% in Top-25). | A |
| `window-26-50` (`59161547`) / `window-51-75` (`59160797`) | `wave_d_s4` (`0.482`) | `0.000` / `0.004` | <= 0.8% at Places 26–50; ~2.6% at Places 51–75; ~38% outside Top-75. | A |
| `bottom-40-spectral` (`59183865`) | `wave_d_s4` (`0.482`) | `0.174` | Bottom 40% still scores ~0.435; rules out `>= 15%` wrong-formula collapse (`<= 6%`). | A |
| `heavy-half` (`59183866`) | `wave_d_s4` (`0.482`) | `0.274` | Heavy (`> 348 Da`) ~0.548 vs light ~0.416; rules out heavy collapse. | A / B |
| `unannotated-db-at-place` (`59413117` / `59564617`) | `0.492` / `0.494` | `0.053` / `0.053` | Exact `Class 2B` score (`w_C2B = 14.6%`); unchanged from `0.492` to `0.494`. | A |
| `zero-prior-rerank` (`59447875`) | `w14_fast_bundle` (`0.485`) | `0.449` | Pure spectral ordering without priors drops `-0.036` on unpromoted DB rows. | A |
| `preshortlist-rescues-only` (`59517049`) | `w14_fast_bundle` (`0.485`) | `0.000` | Place-`#101+` pre-shortlist burial is zero; permanently closes `K=200` rescue. | A |
| `non-promoted-at-place` (`59564988`) | `w15_0492_anacross` (`0.494`) | `0.400` | Promoted Rank 1 = `0.094` (`19%`); non-promoted neural = `0.400` (`81%`, `0.347` annotated). | A |
| `c3-generated-pool-only` (`59565395`) | `w16_sub1_c3_placer_twohop` | `0.025` | Existing 1-hop + 2-hop pool holds `+0.025` standalone Class 3 MRR (matches `m7_probes` `0.0270` OOS). | A |

## 4. Remaining weak areas & binding dead-end rules

- **Weakness map ([weakness_map/README.md](../results/weakness_map/README.md)):** On `np_0_4` (`wave_d_s4_t1a`), CHO
  molecules hold 86% of lost in-DB score (`0.632` vs CHNO `0.869`), repeating across Enveda, Public NP, and GNPS.
- **Dead-end ledger ([graveyard.jsonl](graveyard.jsonl)):** Read before every wave. Rules that bind most often:
  - Keep database/literature priors frozen and `0%` spectral-to-prior shrinkage (`stdR == 1.0`).
  - Keep `flare_v1` intact (`strip_stereo=False` parity); every submission dropping `flare_v1` dropped on the public board.
  - Never route high-exposure training-memorized models (`MA-1A`, `+0.647 z` DiD) at high weight inside `combiner_v2`.
  - Never replace hard library promotion with a continuous term or score-gated promotion.
  - Never widen `K=200` pre-shortlists (`59517049 = 0.000`), never mix noisy generators into the active 1-hop specialist
    pool, never gate Class 3 on `n_live == 0` orphans, and never evaluate Class 3 on oracle formulas or leaky clusters.

## 5. Active keep-gates & guardrails

- **Primary keep signal:** `m7_probes`-weighted `boardsim_ac dev_2_3` expected board MRR
  ([`m7_probes.json`](../results/w16_probe_calibration/m7_probes.json); also report [`m7_probes_s2_p3cal.json`](../results/w16_probe_calibration/m7_probes_s2_p3cal.json)
  on unweighted `1,175`-mol `s2_eval` tables) alongside `dev04_cube` (`enveda_0_4` + `timsbench`).
- **Neural-model non-regression ([AGENTS.md](../../AGENTS.md)):** Never ship a neural-model change that lowers
  `enveda_0_4` or `timsbench` (check unrounded paired differences).
- **Non-neural ranking/placement changes:** Require 10,000-rep paired bootstrap 95% CI `> 0` on `m7_probes` expected board
  MRR (or LAO `np_annotated ΔNet@25%`), protect `Class 2A` Rank 1 (`H_top1 == 0.0000` preferred), and verify no severe
  `enveda_0_4` / `timsbench` regression.
- **Locked guardrails:** Zero leakage (`collect_banned_keys()`, strict `Tier 3B` `T >= 0.72` cluster-out), all model-health
  gates (`pipeline/model_health.py`), fresh read-only reviewer `PASS` pre-run & pre-merge, skip external CASMI by default
  unless explicitly requested, and explicit user approval before any Kaggle upload/submission.

## 6. Track outcomes (Waves 1–17)

Full Wave 1–14 workstream tables and individual experiment citations live in
[archive/three_track_roadmap_w14.md](archive/three_track_roadmap_w14.md).

| Track | Shipped `KEEP` milestones on `main` | Closed / ruled out | Current Wave 17 focus |
|---|---|---|---|
| **Track 1: Order (no training)** | `S4` fixes (`0.482`), **1A** safer library rule Phase 1 (`0.486`) & Phase 2, **1C** `batch_delta_net`, **W9-G** MetaSci CC0 overlay (`0.491`), **T27** 0-isomer gap-fill. | **1B** `APRIOR`, **1D** `E180X` tail-push, `K=200` pre-shortlist (`59517049 = 0.000`), continuous library fusion, `W13-A1` neural veto. | `formula_rank` recall audit & parent-guided formula rescue; no small in-DB tweaks. |
| **Track 2: Reach (Class 3)** | **2A** grounded 1-step VNP (`0.488`), **2B** regio v2, **Unified Reach v2** (`0.491`), **Reach v3** tiered placement (`0.491`), **W9-E** `#51a/#51b`, **Reach v4** (`#57` + `#36` shift + `#59v2` 839k predicted parents + `#22` formula rescue, `0.492`), **W16 Sub #1** `C3Placer` + live 2-hop (`0.494`, `59542674`), **W16 Sub #2** live `W1-A v2` search + Track `O5` routing (`59663882`). | Blind de-novo (`DiffMS`, `SAFE-GPT`, `MS-BART`), ungrounded Pickaxe, `n_live==0` orphan triggers, mixed 2-hop pools, `T35` Rank-1 Bayes placer (`0.486`). | Novel-scaffold Class 3 generation & search (`Big 1D` / `W1-A` / enzymatic expansions) with `rank23_strict` `Class 2A` Rank-1 protection. |
| **Track 3: Neural models** | **Wave D** (`ens4_AB_ema` + `GLACIER v2` + `FLARE v1+v2` + `ICEBERG 2.1` + `combiner_v2`, `0.476`), **W13-C1 v2** subformula ranker (`0.492`), **W15 `F7-AnaCross`** 2-seed relative comparator (`0.494`, `59504538`), **W16 perf** C++/`2× T4` speedups. | Stereo-stripped `v3`/`v3.1`, same-family `FLARE v3`/`GLACIER v3` retrains, `LCHO-01..10`, `QM-01..03`, `T08` high PubChem weight (`0.485–0.487`), high-weight exposed `MA-1A` in `combiner_v2` (`0.484`/`0.477`). | Low-exposure `Class 2A` neural ranking (`F7-AnaCross` upgrades) & accelerated neural search scoring. |

## 7. How to run and judge an experiment

- **Live state & worktrees:** `.venv/bin/python scripts/swarm_status.py show`, `cpu-budget`, `worktree-audit`;
  `scripts/prune_stale_worktrees.py` (`--dry-run` default);
  `scripts/new_worktree.sh <name> --track <track> --hypothesis "<claim>" --owns "<paths>"`; `.venv/bin/python -I pipeline/paths.py`.
- **Tests & preflight:** `scripts/run_tests.sh fast` during work, `scripts/run_tests.sh full` and
  `.venv/bin/python scripts/preflight_branch.py` before review. Cap local CPU `stage.py` smokes via
  `scripts/fast_live_smoke.py` (`2–3` mols, `< 5 min`).
- **Judges & evaluation:** `pipeline/evaluation/judge.py` (`cube`, `dirs --baseline-profile`, `lao`, `--out-json`),
  `pipeline/evaluation/boardsim_ac.py` (with `pipeline/results/w16_probe_calibration/m7_probes.json`),
  `pipeline/evaluation/cube_hooks.py`, and `pipeline/evaluation/frozen_baselines.py`.
- **Options, Colab & Kaggle:** Declare options once in [pipeline/config.py](../config.py) (`--profile <name> --set K=V`).
  Follow [COLAB_OPERATIONS.md](../results/simulator_timstof/COLAB_OPERATIONS.md) + `pipeline/colab_client.py` for GPU
  runs and [deploy/README.md](../deploy/README.md) for user-approved Kaggle deployments.

## 8. Where things are

| What | Where |
|---|---|
| Rules, evaluation lock, model-health gates, merge policy | [AGENTS.md](../../AGENTS.md) |
| Current best model, checkpoints, active profiles | [CURRENT.md](../CURRENT.md) |
| Chronological merge history | [HISTORY.md](../HISTORY.md) |
| Complete Kaggle submission ledger | [SUBMISSIONS.md](../deploy/SUBMISSIONS.md) |
| Class 3 strategic memo & ROI filter | [going_big_class3_strategy.md](going_big_class3_strategy.md) |
| `m7_probes` hidden-board calibration & historical probes | [w16_probe_calibration/README.md](../results/w16_probe_calibration/README.md), [board_probes/README.md](../results/board_probes/README.md) |
| Board forecast lessons & weakness map | [forecast.md](../results/evaluation/board_moves/forecast.md), [weakness_map/README.md](../results/weakness_map/README.md) |
| Dead-end ledger & unmerged branch records | [graveyard.jsonl](graveyard.jsonl), [unmerged_branch_records.md](../results/unmerged_branch_records.md) |
| Permitted data & model licenses | [other_data.md](../../other_data.md) |
| Coordinator prompt & Wave 1–14 roadmap archive | [swarm_coordinator_prompt.md](swarm_coordinator_prompt.md), [archive/three_track_roadmap_w14.md](archive/three_track_roadmap_w14.md) |
