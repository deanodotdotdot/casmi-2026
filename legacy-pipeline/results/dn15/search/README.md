# DN15 global molecular search

Three predeclared experiments completed on the full 2,146-molecule adaptive DEV panel (894 A, 242 B, 1,010 hard). Population crossover added 8 exact and 11 radius hard answers; disagreement particles added one in each condition. None of these newly reached hard answers earned score credit under the frozen insertion rule. All three arms reduced overall MRR and increased insertion costs. These are coverage findings, not a score improvement or a serving recommendation.

The [decisions](DECISIONS.md) were fixed before comparative reads. Primary algorithm sources include [FOAM](https://arxiv.org/abs/2602.07709), its [official code](https://github.com/coleygroup/foam), and [graph genetic search](https://doi.org/10.1039/C8SC05372C). Only algorithm ideas were reimplemented: no external checkpoints, representation training, new negative pools or GPU jobs were used.

## Paired outcomes

Counts below are condition rows. New raw reach equals new capped reach in every arm. All original baseline answers were retained. The comparator is the pinned round10 mass_feasible channel; v20's full fit is in-sample on these DEV rows. The baseline exact/radius reach is 279/196 overall and 18/14 hard; its MRR is 0.0507921715/0.0300093197. [Full control reproduction](control_reproduction.json), [selection parity](mass_feasible_selection.json).

| Arm | Condition | New A / B / hard reach | New total reach | All-DEV ΔMRR [95% interval] | Hard ΔMRR |
|---|---|---:|---:|---|---:|
| [Posterior-target annealing](posterior_annealing.md) | exact | 1/0/0 | 1 | -0.004147 [-0.005965, -0.002563] | -0.000594 |
| [Posterior-target annealing](posterior_annealing.md) | r0.7 | 1/0/0 | 1 | -0.002936 [-0.004520, -0.001584] | -0.000495 |
| [Likelihood-guided population crossover](population_crossover.md) | exact | 18/5/8 | 31 | -0.005871 [-0.008574, -0.003308] | -0.001089 |
| [Likelihood-guided population crossover](population_crossover.md) | r0.7 | 20/3/11 | 34 | -0.004101 [-0.006524, -0.001864] | -0.000693 |
| [Disagreement particle search](disagreement_particles.md) | exact | 6/4/1 | 11 | -0.005778 [-0.007922, -0.003681] | -0.000990 |
| [Disagreement particle search](disagreement_particles.md) | r0.7 | 6/1/1 | 8 | -0.003868 [-0.005825, -0.002050] | -0.000594 |

Each linked trial report contains its paired coverage/scores/costs, all A/B/hard results, full nn_lib distributions, descriptive paired bootstrap intervals (4,000 replicates, seed 20261107), and the conservative 2,125-ID encoder-alias screen. The screen also has negative overall score deltas for every arm. Row-level novelty is in [novelty.csv](novelty.csv). Intervals are unadjusted for selection among 15 arms. Radius uses the documented depth1000 post-filter approximation; the synthetic hard proxy is not the hidden test. No final-slice, CASMI or confirmation metrics were read.

## Budgets and candidate coverage

Each seeded logical job receives 4,096 proposal attempts, including rejects. Every arm preserves the entire frozen baseline (up to 300 rows) and has a separate 600-new-candidate allowance, for at most 900 retained rows. Raw archives retain distinct valid canonical-SMILES proposals; new candidates are deduplicated by official metric key and heavy composition. The retained-key audit additionally checks key-only equivalence within each query-condition job. [Count definitions](COUNT_DEFINITIONS.md) distinguish proposal rows from uncapped retained unions.

| Arm | Generation seconds | Scoring seconds | Physical / reused jobs | Exact / radius capped-new rows | Exact / radius saturated queries |
|---|---:|---:|---:|---:|---:|
| Posterior-target annealing | 12130.44 | 804.00 | 4901 / 0 | 1,058,633 / 1,055,633 | 1756 / 1751 |
| Likelihood-guided population crossover | 10275.79 | 624.16 | 3237 / 1664 | 997,576 / 994,552 | 1107 / 1100 |
| Disagreement particle search | 9807.59 | 633.52 | 3237 / 1664 | 1,057,736 / 1,054,912 | 1743 / 1744 |

All arms generate new candidates for 1,765 exact and 1,760 radius queries; 764 hard queries in each condition. Every retained row passes the recorded validity checks. The separate cap saturates many queries, but removes no measured new answer reach in these runs. All 4,901 jobs per arm completed, with 4,080 seeded logical jobs; no eight-hour runtime fallback triggered. Reused jobs have byte-identical ordered inputs, the same ID/RNG/settings, unchanged ordering, and zero additional compute seconds. Processing and feature pools were sequenced on CPUs 12–14, with torch numerical pin 4. Total GPU usage and GPU charge are zero.

Q1 reached depth 197, Q2 depth 56 with 488,004 logical valid crossovers, and Q3 depth 59 with 130,560 resampling steps and 1,044,480 restarts. These counters include logical exact-input reuses. Actual mechanism tests and real checkpoint samples accompany the manifests.

## Ranking, insertion costs and interpretation

The compatible frozen scorer uses defined analogue/fragment features and explicit missing values for unavailable encoder/edit/provenance/NP/SA features. Its calibration on stochastic products is unvalidated. There were zero new encoder calls. Historical probabilities retain possible encoder-alias negative exposure; the conservative subset does not establish universal cleanliness. The published threshold .02 and slots 2/5/10 are unchanged.

The held-out crossfit2 cost calculation uses 609 unique IDs across five overlapping groups. All three arms have the same incremental cost deltas against the frozen channel: class1_refs−0.00536092, class2_A−0.00857328, class2_B−0.01172986, regrouped_kept−0.01858273, regrouped_resampled−0.01850274. This published cost calculation shifts the existing held-out ranks by insertion counts. It is not a new full-model fit. Insertion decisions differ on 27 Q2 rows and 31 Q3 rows relative to Q1, even though their resulting ranks and cost deltas are identical. Groups overlap and must not be summed as distinct molecules. See the [decision/effect audit](cost_decision_scope.json) and the three per-arm cost tables and reports.

Historical probabilities are absent for some old baseline candidate jobs; the declared compatible path scores those candidates with missing encoder features. The scopes differ: [Q1](posterior_annealing_fallback_scope.json) 477 jobs (all radius), [Q2](population_crossover_fallback_scope.json) 522 (21 exact/501 radius), [Q3](disagreement_particles_fallback_scope.json) 486 (4 exact/482 radius). None was previously reached or used for insertion costs. Currently scoring rows among them are 0/13/2 respectively; all newly reached hard rows in these scopes score zero. This is distinct from the unused runtime fallback.

The coverage evidence supports further study of stochastic recombination. It does not justify deploying these arms with the current scorer. Revisit with a leakage-audited spectrum-conditioned objective and independently calibrated ranking for generated structures, evaluated on held-out groups. More attempts alone were not tested as a remedy; the present null/negative results apply to these frozen objectives, seed hypotheses, budgets and scoring path.

## Integrity and validation

[Final verification](verification.json) passed all 4,901 jobs per arm: 2,447,194 / 2,303,813 / 2,445,501 retained new rows for Q1/Q2/Q3, with zero duplicate keys within a job and zero baseline-key overlaps. Original input, label, alias-screen and report hashes pass; [source lineage](source_lineage.json) resolves actual generator/evaluator/scorer pins to current bytes and immutable Git. Q1 has no original report-runtime pin; its archived co-committed source is identified as archival evidence only.

The [full-suite record](validation.md) reports 1,071 passed, 26 skipped, one known pre-existing OMP fixture failure, and two absent-MoNA collection errors. All 16 owned search tests pass. No new failures occurred; the shared fixture fix remains manager-owned (`f6413aa`). Startup lab check passed 10 tests; doctor code-only passed 36 checks with pre-existing champion drift recorded. No hashes were reblessed.

Generation inputs omit answers and answer-derived groups/formulas/fingerprints. Visible references, query twins and benchmark/final/alias exclusions were audited; no representation training or negative pools were created. The final slice supplied exclusion IDs only. One Q1 molecule was replayed exactly in exact/radius/class1 conditions; all three algorithms have deterministic fixture tests. This is not real-query replay of all three algorithms. Full parent-by-parent mutation traces were not archived; source/input/RNG pins, the scoped replay and actual mechanism counters define the provenance available.

The original round10 directory disappeared during Q1. All 18 original input/result/exclusion pins were recovered exactly or remained available, with failures and path-only recovery receipts preserved; no hashes were reblessed. The champion parameter mismatch was pre-existing and remains recorded. See [recovery](RECOVERY.md), [verified recovery](recovery_verified_1.json) and [reproduction notes](REPRODUCTION.md).

Sealed trial commits: Q1 c34818f, Q2 0891d14, Q3 c74934a. Source/evidence and completion receipt commits are named in [STATUS.md](STATUS.md). Shared serving, policy, champion, interfaces and other workers' results were not changed. No push or submission was made.
