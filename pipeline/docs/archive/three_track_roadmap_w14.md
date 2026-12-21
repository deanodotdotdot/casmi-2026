# Three-track roadmap

*Written 1 December 2026. Revised the same day, after each of its claims was checked against the repository and the
per-molecule records, and after an independent review. It says where the pipeline loses score, how sure we are of each
finding, and which experiments follow. It holds no live state. Read the commit, the worktrees, the disk and the Colab
balance from the tools in [section 9](#9-how-to-run-and-judge-an-experiment), and the current best model from
[CURRENT.md](../CURRENT.md).*

## 1. Summary

- **The task.** The Kaggle code competition `enveda-CASMI26-molecule-id-mass-spectra` has about 400 hidden timsTOF
  natural-product molecules. We submit up to 25 candidate structures for each. The score is MRR@25 on the first 14
  characters of the InChIKey (`competition_key`). A notebook has 9 hours on 2× Tesla T4 (ours takes about 55 minutes),
  and we have 5 submissions a day.
- **The board's noise.** The public board scores about 125 of the molecules. One more answer at place 1 is worth about
  `+0.008`. A board difference under `0.03` is noise ([AGENTS.md](../../AGENTS.md)).
- **Standing on 2 December 2026.** Ours: `0.491` (Unified Reach v2 on the order stack, profile [`wave_d_s4_t1a_v2_t1c_reach_v2`](../profiles/wave_d_s4_t1a_v2_t1c_reach_v2.json),
  submission `59258970`; before it `0.488` Wave D + S4 + Track 1A + Track 2A `59226860`; cube baseline `0.486` Wave D + S4 + Track 1A `59224763`; Option B `59236448` scored `0.487`). Best public notebooks: `0.511` to `0.512` (grade C; on 2 December 2026 the titles of public notebooks claim up to `0.516`). Gold medal line: `0.527`. First place: `0.569`.
- **What is measured.** Each finding has a grade ([section 2](#2-how-sure-we-are)).
  1. On the board, about 80% of the lost score is reach and about 20% is order. The answer is not among our 25
     guesses for about 41% of the scored molecules, and it is at places 2 to 25 for about 15% (grade A).
  2. A wrong formula explains few of the missing answers: 6% of the test at most (grade A). So most of them are
     probably structures in no database our index was built from. That is an inference, not a measurement (grade B):
     the probes do not separate it from an answer below place 100 or one cut before the ranking stage.
  3. On the natural-product folds (`wave_d_s4_t1a`), molecules of carbon, hydrogen and oxygen only (CHO) hold 86% of the lost score. They
     score `0.632`; molecules that also hold nitrogen (CHNO) score `0.869` (grade A on the folds; not measured on the
     board; up from `0.588` vs `0.850` on `wave_d_s4`).
  4. On the natural-product folds (`wave_d_s4_t1a`), the library's remaining wrong promotions cost `0.051` (down from `0.087` on `wave_d_s4`), and most on molecules measured in both
     polarities (`−0.063`) and on CHO molecules (`−0.059`; grade A on the folds).
  5. The lighter half of the board scores lower than the heavier half, but the board reading is inside its noise
     (grade B). On the folds (`wave_d_s4_t1a`) the light half (`0.684`) is weaker than the heavy half (`0.720`) by `0.036` (down from `0.058` on `wave_d_s4`).
- **The three tracks.**
  1. **Track 1, order, no training:** layers that the best public notebooks report and that our pipeline lacks, and a
     safer library rule.
  2. **Track 2, reach, no harm:** candidates that are in no database, capped so that they cannot push a known answer
     down.
  3. **Track 3, order and reach, with models:** stronger spectral evidence for the molecules the weakness map names,
     and deeper generation.

## 2. How sure we are

Every finding below carries one of three grades. The grade is about noise, not about importance.

| Grade | Meaning |
|---|---|
| A | We measured it, and it is larger than the noise of its instrument: a board move of `0.03` or more; a probe reading more than two standard errors from the alternative it is set against; a local paired difference whose 95% interval excludes zero. |
| B | We measured it and it is inside the noise, or we infer it from a measurement. Read it as a direction, not as a result. |
| C | Another team reported it. We did not reproduce it, and the repository holds no copy of the source. |

- A grade on the development folds says nothing about the board until a submission tests it.
- Evidence must be a committed record. A worktree is removed when its work ends, so a number that lives only in a
  worktree's `build/` is lost with it. This happened on 1 December 2026 ([section 6](#6-the-local-diagnostics-of-30-november-2026)).
  The test `pipeline/tests/test_docs_references.py` now fails when this document cites a worktree or a missing path.

## 3. Where the answers are on the board

Six probes ran the `wave_d_s4` pipeline unchanged and submitted other guesses, so that each score reads one quantity
([the probes' page](../results/board_probes/README.md), [30 November](../results/board_probes/probes_2026-11-30.json),
[1 December](../results/board_probes/probes_2026-12-01.json)).

| Probe (submission) | Score | What it reads | Noise | Grade |
|---|---:|---|---|---|
| `first-only` (`59141373`) | `0.433` | The answer is at place 1 for 43.3% of molecules. | Rounding only. | A |
| `tail-shuffle` (`59141374`) | `0.451` | The answer is at places 2 to 25 for about 15.3%, so it is among the 25 for about 58.6%. | Standard error 3.2 points (53% to 65%). | A |
| `window-26-50` (`59161547`) | `0.000` | No molecule, or one, has its answer at places 26 to 50. | Exact bound. | A |
| `window-51-75` (`59160797`) | `0.004` | About 2.6% (2 to 8 molecules) have it at places 51 to 75. | Standard error 1.9 points. | A |
| The rest | | About 38% (31% to 46%) have no answer in the first 75 places. | Standard error 3.7 points. | A |
| `bottom-40-spectral` (`59183865`) | `0.174` | The 40% of molecules with the weakest spectral score still score about `0.435`; the other 60% score about `0.513`. A wrong formula for 15% or more of the test is rejected (`p < 0.004`; the estimate is 0% to 6%). | The band was written before the submission. | A |
| `heavy-half` (`59183866`) | `0.274` | The heavier half (over about 348 Da) scores about `0.548`; the lighter half scores about `0.416`. | The difference is `+0.132`. Against equal halves that is `z = 1.2` (`p = 0.23`). | A that the heavy half is not worse by `0.10` or more (`p < 0.002`); B that the light half is the weaker one |

**What follows.** The board's lost score is `1 − 0.482 = 0.518`. The molecules with no answer among the 25 lose
`0.414` of it, about 80% (68% to 91%). The molecules with the answer at places 2 to 25 lose `0.104`, about 20%. A
perfect order of the 25 guesses we submit now would score about `0.586`. So order alone cannot pass first place
(`0.569`) with any margin, and reach is the larger loss.

## 4. Where the model is weak

### 4.1 The weakness map

[The weakness map](../results/weakness_map/README.md) is written by a script from the frozen per-molecule records of
the current best model (`wave_d_s4_t1a`). Run it again when the model changes:
`.venv/bin/python -I pipeline/evaluation/weakness_map.py --baseline wave_d_s4_t1a --out pipeline/results/weakness_map`.

The table reads the natural-product folds: the 1,029 molecules of Enveda natural products, TIMS Bench plant standards
and Public natural products in development folds 0 to 4 (the judge's `np_0_4`). The score is MRR@25 with the answer's
own reference spectra hidden (`noref`). "Share of lost score" is the part of the pool's whole loss that the slice
holds. All grades in this table are for the natural-product folds.

| Weak area | Molecules | Score | Compare with | Share of lost score | Grade | Workstream that targets it |
|---|---:|---:|---|---:|---|---|
| **CHO molecules** (carbon, hydrogen and oxygen only) | 717 (70%) | `0.632` | CHNO `0.869` | 86% | A | None by name. 1A in part; Track 3. |
| CHO and light (348 Da or less) | 335 (33%) | `0.601` | CHO and heavy `0.660` | 44% | A | The same. |
| **The library's wrong promotions**: the score with the library on minus the score with it off | 1,029 | `−0.051` (`−0.061` to `−0.042`) | It should be zero or above. | n/a | A | 1A (Phase 1 cut it from `−0.087`; Phase 2 cuts further). |
| The same, molecules measured in both polarities | 511 (50%) | `−0.063` | positive only `−0.037` | n/a | A | 1A. |
| The same, CHO molecules | 717 | `−0.059` | CHNO `−0.035` | n/a | A | 1A. |
| Light molecules (348 Da or less) | 506 (49%) | `0.684` | heavy `0.720` | 52% | A | 1A. The gap is `0.036`, a seventh of the CHO gap. |
| Molecules seen only as sodium or potassium adducts | 15 | `0.426` (`0.22` to `0.64`) | all `0.703` | 3% | B (15 molecules) | None now. |

More facts from the same record:

- **The CHO gap is not an effect of mass or of crowding** (grade A). CHO molecules are heavier than CHNO molecules
  (median 356 Da against 312 Da), and their formulas hold fewer known isomers in the index (median 719 against 2,239).
  Seven cells of equal mass half and equal isomer count hold 10 molecules of both classes. In each, CHO scores `0.22`
  to `0.38` lower, and each interval excludes zero.
- **The CHO gap repeats** in the three development datasets that are large enough to read, which come from separate
  sources of spectra: Enveda natural products `−0.146` (`−0.235` to `−0.055`), Public natural products `−0.271`
  (`−0.322` to `−0.218`), GNPS timsTOF stress `−0.272` (`−0.309` to `−0.235`). TIMS Bench plant standards points the
  same way with 17 molecules.
- **Where the CHO loss sits.** Answers at places 2 and 3 hold 37% of it, answers at places 4 to 25 hold 45%, and
  answers outside the 25 hold 19%. A reranker that leaves places 1 and 2 fixed cannot reach the first part.
- **Why isomers are hard to separate.** Three studies of mid-November 2026 read this on the pipeline of that time.
  They read every molecule, not CHO alone, and two of them read the external sets as well as Enveda natural products.
  - The answer explains almost no peak that its isomers do not explain: 0.0% of the query's intensity on Enveda
    natural products and 0.14% on Public natural products ([the record](../results/isomer_rank/fragment_variants.md)).
  - Real spectra do not separate every isomer either. Ranked by real reference spectra, the answer is first among the
    candidates of its formula that have one for 73% to 81% of molecules. A perfect simulator would gain 7 to 19 points
    of "first" over GLACIER on those candidates ([the record](../results/failure_study/spectrum.md), part 4).
  - The simulator is a limit. GLACIER's simulation of the answer matches a clean real spectrum at a median cosine of
    `0.453`, and the best of about 100 isomers' simulations matches at `0.506`
    ([the record](../results/failure_study/models.md), answer 1). Training GLACIER's intensity stage on our spectra
    brought the answer's simulation closer to the query (`0.371` to `0.425` for CHO answers) and its rivals'
    simulations by as much, so the ranking did not move ([the record](../results/glacier_finetune/README.md)).

  So evidence about which peaks a candidate can explain cannot separate isomers. Evidence from peak intensities is
  limited by the simulators and, for one molecule in four or five, by the spectra themselves.
- **Crowding is not a weak area of its own.** A formula with up to 100 known isomers scores `0.791` (194 molecules).
  Above 100 the count does not order the score: each band up to "over 3,000" scores `0.61` to `0.70`.
- **GNPS timsTOF stress is different.** CHO molecules hold 56% of its lost score, not 86%. A molecule with one
  spectrum scores `0.462` there, and a molecule with three or more scores `0.811`. The natural-product folds do not
  show that gap (`0.656` against `0.664`), so read it as a property of the stress set.

### 4.2 The development folds are not the board

| Where | Molecules | Score | Answer at place 1 | At places 2 to 25 | Outside the 25 |
|---|---:|---:|---:|---:|---:|
| Natural-product folds (`wave_d_s4_t1a`), `noref` | 1,029 | `0.703` | 58% | 36% | 7% |
| Enveda natural products (`wave_d_s4_t1a`), `noref` | 168 | `0.835` | 74% | 24% | 2% |
| Public board (probes on `wave_d_s4`) | about 125 | `0.482` | 43% | 15% | 41% |

The development folds hold known structures only. So they cannot show the board's largest loss (reach), and they
hold more than twice the board's share of molecules whose order can still improve. Two rules follow.

**A forecast rule for a change of order.** It is arithmetic on the place shares. It is a rule of thumb with two cases
behind it, neither of them a clean test.

- **A gain** can come only from molecules with the answer at places 2 to 25. Multiply a gain on the natural-product
  folds by `0.4` (15% ÷ 40%), or a gain on Enveda natural products by `0.5` (15% ÷ 29%).
- **A loss** comes from molecules with the answer at place 1. Multiply a loss on the natural-product folds by `0.8`
  (43% ÷ 53%), or a loss on Enveda natural products by `0.6` (43% ÷ 68%). So a net local reading that mixes gains and
  losses understates the harm on the board. Read the judge's counts of molecules that rise and fall, not the net alone.
- **The two cases so far.** The S4 change gained `+0.0049` on the natural-product folds and `+0.0120` on Enveda
  natural products. The rule gives `+0.002` from the first and `+0.006` from the second, and the board moved `+0.006`.
  S4 also changed the formula stage, so it was not a change of order alone. The v3.1 stack read `+0.0026` on the
  natural-product folds and `−0.0088` on Enveda natural products. The rule gives `+0.001` from the first and `−0.005`
  from the second, and the board moved `−0.013`. Both board moves are inside its noise, and the second case was read
  after the submission, not before.
- **Read Enveda natural products first.** In both cases the board went the way of Enveda natural products. Across
  four submissions the board followed that set and moved against CASMI 2022 transfer
  ([SUBMISSIONS.md](../deploy/SUBMISSIONS.md), the submission of 1 December 2026).
- **What the rule assumes.** A molecule gains as much on the board as on the folds. The board's chemistry is that of
  the folds. The share of the test that has a reference spectrum in the library is that of the mode read.
- Write the forecast before the run, and write the outcome beside it in [section 8](#8-the-three-tracks).
  [The forecast's record](../results/evaluation/board_moves/forecast.md) lists the readings that have misled before.

**A change of reach has no reading on the plain development folds.** Use the leave-answer-out protocol of Track 2.

### 4.3 What the board can confirm

The CHO gap is not measured on the board. One subset probe could test it: it would keep the real guesses of 40% of
the test, all of them molecules the pipeline calls CHO. Its chance to show the gap that the folds predict is 14% to
41% ([the weakness map](../results/weakness_map/README.md), last section, with its assumptions). The `heavy-half`
probe had the same limit and read `z = 1.2`. So a probe would most likely give a direction and not a result. Whether
that is worth a submission is the user's decision. Until then the evidence for the CHO gap is its size on the folds
and its repeat across three datasets.

## 5. What other teams report

All of this section is grade C: the public notebooks of `ishankarnick`, `alexchilton`, `goodpjw2008` and
`adityaraj0612` (`0.511` to `0.512`) report these numbers. Each step is one submission on their stack, and each is
under the `0.03` noise rule that we apply to ourselves. The repository holds no copy of the notebooks.

- **Their gain over us is at places 1 and 2, not in reach.** A public stack at `0.509` scored `0.464` with place 1
  alone (ours: `0.433`) and `0.500` with places 1 and 2. Places 3 to 25 added `0.009`.
- **Layers they report and we lack:**

| Layer | Reported gain | Our state |
|---|---:|---|
| `APRIOR`: a prior from which adducts were observed, allowed to change place 1 | `+0.008` over three steps | [`pipeline/aprior/`](../aprior/scorer.py) exists and is off in `wave_d_s4`. We read it flat twice ([workstream 1B](#track-1-order-with-no-training)). |
| `ExtLib`: more measured reference spectra, with NIST removed | `+0.006` | Not built. |
| `Omni-Adduct N-1c`: networking between the test's own molecules | `+0.005` | We built a term of this kind (`pipeline/isomer_rank/batch_term.py`). Its board check showed no difference ([workstream 1C](#track-1-order-with-no-training)). |
| `UNIQ` (one answer per test molecule), `E180X` (synthetic candidates pushed down), `FR 3-25` (a bond-cleavage reranker on places 3 to 25) | `+0.005` together | `E180X` exists for the library only (`e180_library_policy = high_gate`). Our own readings of `UNIQ` (1C) and of fragment evidence ([section 7](#7-dead-ends)) found no gain. |
| One-step virtual natural products, one slot, ordered by the parent's measured spectrum | `+0.006` | Our ungrounded version lost `0.005` ([graveyard](graveyard.jsonl)). |

- **Limits they report for generation.** The virtual tier alone scored `0.023`. Parent-spectrum evidence used against
  place 1 lost `0.002`. A de-novo generator alone scored `0.011` and lost `0.003` when merged without calibration.

## 6. The local diagnostics of 30 November 2026

Four experiments ran in four worktrees, which committed nothing and were deleted on 1 December 2026. Their summaries,
scripts and code were recovered from the agent sessions' logs into
[`pipeline/results/local_diagnostics_2026-11-30/`](../results/local_diagnostics_2026-11-30/README.md). Their result
tables were not recovered, so none of these numbers can be made again without a new run. Treat each as a recorded
reading, and run the experiment again before a new decision rests on it. All ran on development folds 0 to 4;
Prototype #1 also had one locked external check.

- **A detector of out-of-database molecules does not work** ([record](../results/local_diagnostics_2026-11-30/cause1_detector/summary.md)).
  From spectral scores alone the detector's AUROC is `0.557` on the natural-product folds and `0.579` on Enveda natural
  products; at 50% recall it flags 34.8% of the molecules solved at place 1. The `bottom-40-spectral` probe agrees
  (grade A).
- **With the answer deleted, the top guesses are close to it** (the same record). The answer's formula is the formula
  of a top-5 guess for 99.4% of molecules, and its Murcko scaffold for 61.6% (76.5% on Enveda natural products). No
  top-5 guess is a mass-shifted one-step edit, because the mass filter removes them.
- **The formula stage is not the loss** ([record](../results/local_diagnostics_2026-11-30/shortlist_k200/summary.md)).
  It keeps the answer's formula for 100% of Enveda natural products, 99.42% of the natural-product folds and 95.30%
  of GNPS timsTOF stress. A shortlist of 200 gains `+0.0000` on the natural-product folds and `+0.0023`
  (`+0.0010` to `+0.0038`) on all development folds, for 34 more minutes on Kaggle.
- **More public databases do not help** ([record](../results/local_diagnostics_2026-11-30/db_audit/summary.md)). The
  index covers 99.6% to 99.99% of 20 public databases. Inside 150 to 1,200 Da they hold 1,495 structures that the
  index lacks, and 1,097 of those are under a clear licence.
- **Prototype #1, a generator of same-formula isomers, must not ship as it is**
  ([record](../results/local_diagnostics_2026-11-30/regio_gen/summary.md),
  [the locked external check's printed table](../results/local_diagnostics_2026-11-30/regio_gen/locked_external_check_stdout.txt)).
  With the answer deleted it puts the answer among the 25 for 22.1% of CASMI 2022 transfer's key row (172 molecules)
  and 34.2% of CASMI 2017. But on CASMI 2022 transfer's 201 PubChem-only molecules it harms 45, and the net at a 25%
  share of missing answers is `−0.0152` (`−0.0221` to `−0.0089`). Its candidates took the prior of the top known
  candidate less 4, so they outranked real answers with low priors and filled about 11.5 of the 25 places. That
  external check was read once. Do not tune on it.

## 7. Dead ends

[`graveyard.jsonl`](graveyard.jsonl) holds the dead ends recorded so far: each idea with its evidence, the reason it
failed and the rule it left. `scripts/swarm_status.py show` prints the rules. The list is not complete. On 1 December
2026, 38 local branches were not merged into `main`, and 36 of them were not on `origin`. They held the records of
the experiments that stopped on them: 38 summary pages with their result files and scripts. Those records were copied
to `main` that day, and [one page lists them](../results/unmerged_branch_records.md). The branches themselves
were pushed to `origin` the same day. Before you propose an experiment, read the dead ends and
that page.

The rules that bind most often:

- Do not fit the database or literature priors again on the development folds, and do not let a fit move weight off
  the spectral evidence ([AGENTS.md](../../AGENTS.md) has the exact rule from the `0.381` submission).
- Do not replace the library's hard promotion with a continuous term, and do not gate it on the candidate's score: a
  score gate gained on the development folds and stopped true library hits on the external check
  ([the record](../results/isomer_rank/library_term.md)).
- Do not widen the formula stage (a wider ppm window, a lower `min_share`) to find missing answers.
- Do not use a spectral-confidence signal, or a parent's spectrum, to replace the candidate at place 1.
- Do not give a generated candidate a known candidate's prior, and do not let generated candidates take more than
  two places.
- Do not build a reranker on which peaks a candidate's fragments explain
  ([the record](../results/isomer_rank/fragment_variants.md)).
- Do not add ICEBERG as a plain ensemble term on every molecule: it lost at every weight on the Wave 3 stack
  ([the record](../results/iceberg_timstof/iceberg_dev.json)).

## 8. The three tracks

Each workstream names the weak area it targets, a gate on the development folds that stops it, a forecast and an
outcome. Write the forecast before the run. Fill the outcome when the workstream ends, whatever the result. The original
1 December 2026 solo-idea gates below were relaxed by the **4 December 2026 user ruling** to support late-stage
compounding via **CI-Positive Bundling**:

- **Expected-Board-MRR Keep-Gate (6 December 2026 upgrade — refines 4 December CI-Positive Bundling):** The primary keep signal is **`M6`-weighted `boardsim_ac` expected board MRR across all 5 classes** (updated with `Sub #1` `0.053` -> `w_C2B ≈ 13.2%`, submission `59413117`) alongside **`enveda_0_4 + timsbench` joint expected MRR**. For **neural-model changes**, [AGENTS.md](../../AGENTS.md) strictly forbids shipping any change that lowers `enveda_0_4` or `timsbench` (even when CASMI 2022 transfer or other slices rise). For **non-neural ranking, placement, and post-processing changes**, treat `timsbench` (`n = 17`) as a severe-regression sanity check rather than a single-molecule Place-2→3 veto, and permit tiny `np_0_4` / `Class 2A` trade-offs when overall expected board MRR is strictly CI-positive (10,000-rep paired bootstrap 95% CI `> 0`) and `enveda_0_4` does not materially drop.
- **CI-Positive Bundling (4 December 2026 ruling — supersedes high solo hurdles `+0.0015`/`+0.0050` LAO, `+0.010`/`+0.020` Track 3 `np_cho`, `+0.003` Track 1):** An incremental change is also eligible to keep and stack when (a) its 10,000-rep paired bootstrap **95% CI is strictly `> 0`** on `np_annotated` (`Net@25%` vs current Reach baseline) or `np_0_4`/`np_cho` (order), OR it is strictly zero-loss (`worse == 0`) with positive `enveda_0_4` or Condition-C recall, AND (b) it satisfies the real-`timsTOF` non-regression rule above (**`>= 0.0000` on the combined stack**).
- **Wave 15+ `L4` GPU Rebalancing (6 December 2026):** Shift from batches of low-ceiling `0-CU` micro-heuristics to **3–5 high-leverage, fully funded `L4` GPU bets** (prefer `L4` over `A100` unless steps/CU is proven higher; always warm-start `W13-C1` upgrades instead of cold-starting): (1) longer warm-started `W13-C1` + `T25` 240k alkali/dehydration pack + multi-seed ensemble (`T28`), (2) a learned Stage-2 neural differential discriminator on measured related pairs `(S_query, S_parent, G_cand, G_parent)` to break the Stage-2 decoy wall, and (3) constrained generators (`T22` FOAM crossover on weak-margin queries, `T20` 2-hop) only after Stage-2 discrimination improves.
- **Track 2 LAO & placement relaxations:** Replace the instant `dev_0_4 H_top1 < 0` drop with `enveda_0_4 H_top1 >= 0.0000`, `np_annotated H_top1 >= -0.0015` (at most 1 flip across `1,028` NP molecules when paid back with `ΔNet@25%` 95% CI `> 0`), `dev_pubchem_only H_mrr25 >= -0.005`, and `dev_pubchem_only ΔNet@25% >= -0.0005`. Keep Places `1–3` strictly high-confidence gated while allowing **adaptive `kmax` up to `4–6` in tail slots (`Places 6–25`)** on weak `!promoted` queries (`mean_gen_in_top25 <= 3.5`).
- **Track 3 additive-channel & stop-rule relaxations:** Permit out-of-fold non-negative (`w >= 0`, `5%–25%`) additive channels or mass/adduct/promotion-regime routing (e.g., `> 348 Da` heavy CHO, `!promoted`) with `0%` spectral-to-prior shrinkage and frozen database/literature priors. Lift the 2-run Track 3 stop rule where earlier runs were `< 3 CU` micro-pilots or lacked the new physical data.
- **Locked guardrails (unchanged):** zero leakage (`collect_banned_keys()`, Cond-B Wikidata/ISDB lookup ban, locked single-read CASMI), strict neural-model non-regression on `enveda_0_4` + `timsbench` ([AGENTS.md](../../AGENTS.md)) & `strip_stereo=False` parity (with `timsbench` severe-regression sanity check for non-neural post-processing under strictly CI-positive `M6` expected board MRR), frozen priors & `0%` shrinkage, independent read-only reviewer `PASS` at pre-run & pre-merge gates, all 6 ML tensor-health gates, and explicit user approval before any Kaggle upload/submission.

A gate has up to three parts, and all of them bind:

- **The slices**, which the judge prints ([section 9](#9-how-to-run-and-judge-an-experiment)). Read them with the
  answer's reference spectra hidden (`noref`) unless the gate says another mode.
- **The judge's own verdict.** A change of order needs `KEEP` from `cube` or `dirs`. A Track 2 change needs `KEEP`
  from `lao`, and no `DROP` from `dirs` on its run with the answer present.
- **Checks outside the judge**, where the table names them. The reviewer verifies each one.

### Track 1: order, with no training

The best public notebooks report about `+0.024` from these four layers on their own stack (grade C). By the forecast
rule, 1A and 1B at their minimum gates are worth about `+0.003` together on the board, and more only if a workstream
beats its gate. 1C and 1D have no forecast. The ceiling for every change of order together is `+0.104`.

| Workstream | What it does | Weak area | Gate on the development folds | Forecast | Outcome |
|---|---|---|---|---|---|
| **1A. A safer library rule, and more reference spectra** | Tighten the promotion rule in `pipeline/isomer_rank/library_match.py` where it promotes wrong candidates. Add permitted reference spectra with NIST removed ([other_data.md](../../other_data.md)). Do not gate on the candidate's score ([section 7](#7-dead-ends)). An earlier study found that the rule also misses 27% to 41% of the true hits ([the record](../results/isomer_rank/library_recall.md)); the rule has used the entropy similarity since. | The library's wrong promotions; CHO; both polarities. | `enveda_light_le348` `≥ +0.015`; `np_0_4` `≥ +0.005`; `np_0_4` in `twins` `≥ −0.003`; `np_cho` and `np_both_polarities` gain with the interval above zero; `np_chno` `≥ −0.003`. | `+0.002` at the minimum. Removing the whole cost (`0.087`) would be about `+0.035`: a ceiling, not a forecast. | **Phase 1 promoted champion (`0.486`, sub `59224763`; [`wave_d_s4_t1a.json`](../profiles/wave_d_s4_t1a.json), [record](../results/track1a_library_rule/README.md))** (`min_matched=4`, `cutoff=0.75`, `polarity_blend=0.75`; `np_0_4 +0.0358`, `enveda_light_le348 +0.0608`, CASMI 2022 `+0.0054` noref / `+0.0026` twins; ExtLib audit found all 24 NIST-free `YES_ORDER` libraries already in `reference/`). **Phase 2 merged (`ffeafc9a`, [`wave_d_s4_t1a_v2.json`](../profiles/wave_d_s4_t1a_v2.json), [record](../results/track1a_library_v2/README.md)):** adds `library_min_linear_cosine=0.50` + `library_light_cutoff=0.80` (`<=350 Da`) inside hard S5; `KEEP` vs `wave_d_s4_t1a`: `np_0_4 +0.0128 [+0.0085, +0.0176]` (`+43/-0`), `enveda_0_4 +0.0215`, `enveda_light_le348 +0.0433`, `np_cho +0.0135`, `twins np_0_4 −0.0006`; external CASMI 2022 `noref +0.0030 [+0.0004, +0.0068]` (`key171 +0.0073`), `twins +0.0016`; CASMI 2017 `noref +0.0028 [+0.0005, +0.0062]`. Stacked with 1C in [`wave_d_s4_t1a_v2_t1c.json`](../profiles/wave_d_s4_t1a_v2_t1c.json). **Energy-merged composite reference spectra (Deep Research idea #21) were not kept (2 December 2026, `INCONCLUSIVE`, [record](../results/track1a_energy_merged_refs/README.md), graveyard `energy-merged-composite-refs-02dec`):** `np_0_4` `−0.0016` (`−0.0037` to `+0.0000`) with references hidden and `−0.0009` with twins hidden; a composite lifts 4 of 776 missed true hits over the cutoff, because the misses are matches across instruments, not across collision energies. **Asymmetric cross-adduct library cutoff split (W6-A / stripped idea #34) was not kept (3 December 2026, `DROP`, [record](../results/track1a_cross_adduct_cutoff/README.md), graveyard `w6a-cross-adduct-cutoff-03dec`):** only 3 of 3,370 `noref` molecules rely on `COMPATIBLE_ADDUCTS` fallback under `t1a_v2` against 7 true `twins` answers (`0.83` reads `np_0_4 noref +0.0005`, `twins −0.0017`, 5-fold OOF `+0.0000`). **Zero-prior pure-neural library veto & Soft Rank-2 demotion (`W13-A1`) was not kept (4 December 2026, `DROP`, [record](../results/track1a_w13_neural_veto/README.md), graveyard `w13a1-pure-neural-lib-veto-04dec`):** strict 5-fold nested OOF on `wave_d_s4_t1a_v2_t1c + metasci` read `+0.0000` on `np_0_4 noref` and `enveda_0_4 noref` (`enveda_0_4 twins −0.0030`) because post-`t1a_v2` marginal false promotions sit at median pure-neural rank `3.0–5.5`. |
| **1B. `APRIOR`** | Turn on the adduct-pattern prior ([`pipeline/aprior/scorer.py`](../aprior/scorer.py)). The public gain came with place 1 free to change: say in the record whether place 1 was free. | None by name. Read it on `np_both_polarities`. | `enveda_0_4` and `np_0_4` `≥ +0.003`, in `noref` and in `nolib`; `np_single_adduct` and `dev_pubchem_only` do not fall (no interval below zero). | `+0.001` at the minimum. Reported `+0.008` (C), and `−0.004` when the absent-adduct term was miscalibrated (C). | **Closed (`INCONCLUSIVE`, record `dd5b15d5`, [record](../results/track1b_np_ionization/README.md), graveyard `aprior-np-ionization-02dec`).** Rebuilt as low-DOF Platt-calibrated physicochemical acid/base GBDT on `54,003` multi-polarity mols (`5,679` CHO, `0.834–0.858` held-out Enveda AUCs), yet failed `+0.003` gate (`np_0_4 noref +0.0015 [−0.0002, +0.0034]`, `nolib +0.0020`, `enveda_0_4 +0.0000`, `np_cho +0.0022`) because `wave_d_s4_t1a` already resolves coarse functional-group isomers; remaining near-misses are regio/stereoisomers sharing identical ionization chemistry. |
| **1C. Networking inside the test, and one answer per test molecule** | A pass over the whole test batch: link molecules whose spectra are alike, and stop two test molecules from sharing one answer at place 1. | None by name. | `enveda_0_4` and `np_0_4` gain; `dev_pubchem_only` does not fall. Outside the judge: the run evaluates each dataset as one batch, never one molecule at a time, and makes no link across the train and development split. | Not forecast: it depends on what the test batch holds. Reported `+0.005` (C). | **Merged & wired (`9cd2be8c`, `08a3891d`, [`wave_d_s4_t1a_v2_t1c.json`](../profiles/wave_d_s4_t1a_v2_t1c.json), [record](../results/track1c_delta_network/README.md), [stack record](../results/stacked_t1a_v2_t1c/README.md)).** Confidence-gated biosynthetic-delta batch networking (`batch_delta_net.py`: `nolib_conf` anchors `p1>=0.70`, `modcos>=0.50`, `T^2*(1+exact_ΔF_boost)` over 42 deltas, `query_max_p1=0.90`, `UNIQ` ablated off, `1.65 s`/400 mols). Judge `KEEP`: `np_0_4 +0.0028`, `enveda_0_4 +0.0022` (`twins +0.0062`), `dev_0_4 +0.0025 [+0.0011, +0.0041]`, `dev_pubchem_only +0.0010`. External CASMI 2022: `unseen_noref +0.0022 [+0.0001, +0.0061]`, `key171 +0.0041 [+0.0000, +0.0122]` (`+4/-0`); CASMI 2017 `unseen_noref +0.0000` (`all −0.0047`). Stacked with 1A Phase 2: `np_0_4 +0.0157 [+0.0104, +0.0215]`, `enveda_0_4 +0.0237 [+0.0054, +0.0438]`. |
| **1D. Synthetic candidates pushed down, a mass-only fallback, a shortlist of 200** | A ranking penalty on the candidates that only the synthetic `enveda-180` set holds. A fallback for a molecule with no usable MS2 spectrum. A shortlist of 200 as an option. | None that the folds show. | The penalty has no gate that the folds can read: on the natural-product folds only 12 synthetic-only candidates reach a shortlist, and none is an answer. Keep the fallback (it rescued 11 of 11 empty-spectrum molecules of GNPS timsTOF stress). | The shortlist of 200: about zero on natural products (places 26 to 75 are nearly empty on the board). The penalty: not forecast; it rests on other teams' reports alone (C). | **Closed (`INCONCLUSIVE`, record `fb8c82ac`, [record](../results/track1_e180x/README.md), graveyard `e180x-ranking-tail-push-02dec`).** Exact `+0.0000` on every slice (`99.86%` of `e180_only_keys.npy` are already PubChem-only suppressed). A deeper shortlist was also read twice (17 & 30 November): no gain on natural products. |

Two notes on these gates:

- **`enveda_light_le348` has 79 molecules.** `+0.015` there is two or three molecules moving from place 2 to place 1.
  The condition binds, and it is the noisiest of the six, so read it with `np_cho` (717 molecules).
- **The PubChem-only guard is a GNPS guard.** `dev_pubchem_only` has 501 molecules, and 500 are GNPS timsTOF stress.
  The natural-product folds hold one PubChem-only molecule. No development set can show harm to PubChem-only
  natural products, which is where Prototype #1 failed.

### Track 2: reach, with no harm

About 38% of the board's answers are outside our first 75 places, and most are probably structures in no database
([section 1](#1-summary), item 2). Three attempts to add such structures lost or did nothing, each because generated
candidates pushed known answers down ([graveyard](graveyard.jsonl)). So every Track 2 change must pass the
leave-answer-out gate (`pipeline/evaluation/judge.py lao`):

- **Condition A, the answer present:** the harm `H` to the molecules we answer now, on the annotated and on the
  PubChem-only molecules by themselves.
- **Condition B, the answer deleted from the index:** the gain `G` on the same molecules.
- **Net:** `(1 − p) × H + p × G` at `p = 0.25` and `p = 0.35`, the range of the board's share of missing answers.
- **The gate, as the code has it:** stop on any loss of answers at place 1, on a PubChem-only harm worse than
  `0.005`, or on more than two generated candidates among the 25 on average. Keep needs a net above `+0.005` at
  `p = 0.25` on the annotated natural-product molecules and a net of zero or more on the PubChem-only molecules.

| Workstream | What it does | Why the earlier attempt failed, and the fix | Forecast | Outcome |
|---|---|---|---|---|
| **2A. One-step virtual natural products, grounded in a parent's spectrum** | Derive one-step biosynthetic variants (a methyl, an oxygen, a sugar, and the like) of known natural products that have a measured spectrum. Order the variants by the modified cosine between the query and the parent's spectrum, and by our spectral models. | The earlier version (`0.468` against `0.473`) had no parent spectrum and up to 20 places. Fix: one or two places, at place 2 or lower; use the parent's spectrum to order variants among themselves only; never give a variant its parent's prior. | Reported `+0.006` merged and `0.023` alone (C). Ours: the net at `p = 0.25` from the gate. | **Merged & scored `0.488` on Kaggle (`59226860`, [`wave_d_s4_t1a_t2a.json`](../profiles/wave_d_s4_t1a_t2a.json), [record](../results/track2a_virtual_np/README.md)).** Grounded in `reference/` via modified cosine (`hide`-enforced, 67 exact-`ΔFormula` SMIRKS, `kmax=1`, `min_place=4`, `min_admit_modcos=0.65`, `sp_slot_margin=1.0`, zero parent prior, `parent_modcos` intra-virtual only). Judge `lao --tier dev04`: **`KEEP`** (`np_annotated Net@25%=+0.0170`, `enveda_0_4 +0.0258`, `H_top1=0.0000`). Stacked with 1A v2 + 1C in [`wave_d_s4_t1a_v2_t1c_t2a.json`](../profiles/wave_d_s4_t1a_v2_t1c_t2a.json) (`59236448`: `0.487`), and superseded in Reach by **Unified Reach v2** (Track 3 Item 5 below). |
| **2B. Same-formula isomers, version 2** | Generate isomers of the top exact-mass candidates. Start from the recovered modules of Prototype #1 (`pipeline/results/local_diagnostics_2026-11-30/regio_gen/code/`). They do not run as they are: the prototype's changes to six pipeline files were not recovered. | Prototype #1 gave its candidates a known candidate's prior and filled about 11.5 places ([section 6](#6-the-local-diagnostics-of-30-november-2026)). Fix: one or two places, at place 3 or lower; admit a candidate on its spectral score against the known candidates', with no prior. | The net at `p = 0.25` from the gate. Prototype #1 read `+0.0070` on CASMI 2022 transfer's key row and `−0.0152` on its PubChem-only molecules. | **Merged (`exp-t2b-regio-v2`, [record](../results/track2b_regio_v2/README.md)).** Zero-prior regioisomer v2 (`kmax=1`, `protect_top_m=2`, `gate_anchor=max_top5`, `gate_margin=1.0`, `M_gen=15`, `K_seed=5`, `route_weight=0.5` intra-generated only, raw `sp_plus_f` alone for admission & `spectral_insert`). Judge `lao --tier dev04`: **`KEEP`** (`noref` and `twins`). `np_annotated` `H=−0.0005`, `H_top1=0.0000`, `G=+0.0410`, `Net@25%=+0.0099 [+0.0083, +0.0117]`; `enveda_0_4` `H=0.0000`, `Net@25%=+0.0155`; `dev_pubchem_only` `H=−0.0009`, `Net@25%=+0.0043`; `mean_gen=0.167`; Cond A `dirs` `INCONCLUSIVE` (no `DROP`). Locked external check (`casmi_external_lao.json`, `H_top1=0.0000`): CASMI 2017 `all` `Net@25%=+0.0071 [+0.0034, +0.0112]` (`Net@35%=+0.0104`); CASMI 2022 `key172` `+0.0002 [−0.0021, +0.0026]` (`Net@35%=+0.0012`), `pubchem_201` `H=−0.0039` (`6.2×` lower harm than Prototype #1, below `−0.005` floor), `Net@25%=−0.0029 [−0.0046, −0.0015]`. Standalone post-stage on `main` (Track 2A dominates on both lift and speed). |

### Track 3: order and reach, with models

Tracks 1 and 2 cannot reach first place. Track 3 needs most of the `0.104` of order that is left, and the missing
answers that one-step edits do not reach. Its gates, set on 1 December 2026:

- **A reranker or a retrained model** must gain on `np_cho`, the slice that holds the loss, with its 95% interval
  above zero: by `+0.010` or more for a change with no GPU training, and by `+0.020` or more for one that needs GPU
  training. It must not lower `np_chno` by more than `0.005`. By the forecast rule, `+0.020` on `np_cho` is about
  `+0.004` to `+0.006` on the board (the test's CHO share is not known), less than one molecule at place 1.
- **No fall on real timsTOF natural products.** [SUBMISSIONS.md](../deploy/SUBMISSIONS.md) set this rule on
  1 December 2026, after the v3.1 submission: never ship a change to a neural model that lowers `enveda_0_4` or
  `timsbench`, even when CASMI 2022 transfer rises. The judge's own guard would not have stopped v3.1: it stops a fall
  on `enveda_0_4` only beyond `0.015`, or beyond `0.005` with the interval below zero, and v3.1 read `−0.0088`
  (`−0.0232` to `+0.0034`). So read the two slices yourself.
- **Stop rule:** stop an item after two full runs with no `KEEP`.
- **Every trained model** passes the six model-health gates and the two reviewer gates of [AGENTS.md](../../AGENTS.md).
- **A generator** passes Track 2's gate.

| Item | State and next step | Weak area | Outcome |
|---|---|---|---|
| **1. Clean v3.1 ranker and FLARE** | Done, merged and submitted on 1 December 2026 (profile [`v31_r6_fl31B_v2_t2q`](../profiles/v31_r6_fl31B_v2_t2q.json), frozen in the cube as `v31_r6_fl31B_v2_t2q_zref`). It fixed three training faults of v3: stereochemistry in the training SMILES, simulated spectra under the timsTOF instrument token, and an early stop. | CHO (not moved). | Judge against `wave_d_s4`: `INCONCLUSIVE`. `np_0_4` `+0.0026` (`−0.0027` to `+0.0077`); `enveda_0_4` `−0.0088` (`−0.0232` to `+0.0034`); `np_cho` `+0.0033` (`−0.0037` to `+0.0102`); `np_both_polarities` `+0.0074` (`+0.0018` to `+0.0138`). The CHO gap is as wide on this stack (`0.592` against `0.851`). Submitted on 1 December 2026 (`59210399`): `0.469`, which is `0.013` under `wave_d_s4` and inside the board's noise. It is the third submission with a stereo-stripped FLARE to score under `0.482` (`0.464`, `0.468`, `0.469`). Retired: [SUBMISSIONS.md](../deploy/SUBMISSIONS.md) gives three causes and the gate rule below. |
| **2. ICEBERG on every molecule** | Read on 27 November 2026 on the Wave 3 stack, as an ensemble term beside GLACIER ([the record](../results/iceberg_timstof/iceberg_dev.json)). ICEBERG stays the backfill for molecules seen only as sodium or potassium adducts. Run it wider only with a new design, and read that on `wave_d_s4` first. | CHO (not moved). | Lost. `np_0_4`: `−0.0030` (`−0.0061` to `+0.0001`) at weight 0.15, `−0.0051` (`−0.0098` to `−0.0008`) at 0.25, `−0.0088` (`−0.0161` to `−0.0017`) at 0.50. The record's class `class_CHO_lipid_terpenoid` (431 molecules) read `−0.0025` (`−0.0079` to `+0.0026`) at 0.15. |
| **3. A bond-cleavage reranker & GLACIER peak physics** | Read on 17 November 2026 as variants of the fragment term, one bond cut deeper among them ([the record](../results/isomer_rank/fragment_variants.md)), and on 2 December 2026 as 43 peak-level similarity/IDF/duel features on `GLACIER v2` simulated spectra ([record](../results/track3_glacier_peak_physics/README.md)). | CHO (cannot move it). | **Stopped** (graveyards `fragment-term-variants-17nov` and `glacier-v2-peak-physics-02dec`). Fragment variants read `+0.0025 [−0.0001, +0.0055]`; all 43 `GLACIER v2` peak-physics features were collinear with `g2_hybrid` (`r_cho = 0.806–0.998`), reading `INCONCLUSIVE` (`np_cho −0.0002 [−0.0072, +0.0066]`, `enveda_0_4 −0.0036`, `timsbench −0.0392`, record `e6cd02d9`). |
| **4. A ranker trained on hard CHO isomers** | Items 1 to 3 leave one route to the CHO gap inside the spectrum: evidence from peak intensities, learned on the isomers that are confused now. Train the contrastive ranker with hard negatives that are isomers of CHO answers. Needs GPU: the `+0.020` gate applies. The odds are not good, so say before the run what differs from five earlier results: the two retrained v3.1 models of item 1 lost on real timsTOF natural products; a loss that asked the closest same-formula rival to score lower did not move the ranking when GLACIER's intensity stage was trained ([the record](../results/glacier_finetune/README.md)); small adapters on the ranker's frozen embeddings, trained with a molecule's own candidates as the negatives, read `−0.0024`, `+0.0042` and `−0.0027` in place, each interval holding zero (the records in `pipeline/results/isomer_rank/ranker_adapter/`); the pair model, built to separate a candidate from its neighbours, was stopped ([the post-mortem](../results/pair_model/pilot_post_mortem.md)); and real spectra themselves put the answer first for 73% to 81% of molecules ([section 4.1](#41-the-weakness-map)). | CHO. | **Stopped (2 full runs, no `KEEP`; graveyard `hard-cho-real-only-finetune-01dec`).** Run 1 (`exp-t3-cho-ranker`, [record](../results/track3_cho_ranker/README.md), `ranker_v2_v2_B`, `0.91 CU` T4): `INCONCLUSIVE` (`replaceB_vm` `np_cho −0.0012`, `np_0_4 −0.0009`, `enveda_0_4 −0.0003`, `timsbench −0.0098`; `ens5_vm` `np_cho −0.0001`, `enveda_0_4 −0.0028`). Run 2 (`exp-w2-cho-flare`, [record](../results/track3_cho_flare/README.md), `FLARE v2` Peak-to-Atom MaxSim, zero temp shock `90/150`, gentle LR, `4.40 CU` A100, all 8 health gates `PASS`, internal `val_cho +0.0347` / `val_tims +0.0069`): `DROP` (`replace_v2` `np_cho +0.0011 [−0.0044, +0.0067]`, `enveda_0_4 −0.0052 [−0.0143, −0.0003]`, `timsbench −0.0098`, `dev_pubchem_only +0.0158 [+0.0075, +0.0247]`; `blend50`/`blend30` `INCONCLUSIVE`, `np_cho −0.0001/−0.0003`, `enveda_0_4 −0.0046/−0.0034`). Real-only hard-CHO fine-tuning without the 814k simulated COCONUT distribution lifts PubChem-only/GNPS but stays flat on `np_cho` and erodes real timsTOF natural products. |
| **5. Deeper generation -> Unified Reach v2** | A two-step or scaffold-conditioned generator, grounded in the finding that 61.6% to 76.5% of deleted answers share a scaffold with a top-5 guess. Check the model's license in [other_data.md](../../other_data.md) first. It must beat plain de-novo generation under Condition B. | Reach. | **Merged & wired as Unified Reach v2 (`f906ecfc`, profiles [`wave_d_s4_t1a_reach_v2.json`](../profiles/wave_d_s4_t1a_reach_v2.json) & [`wave_d_s4_t1a_v2_t1c_reach_v2.json`](../profiles/wave_d_s4_t1a_v2_t1c_reach_v2.json), [wiring record](../results/track2_reach_v2_wire/README.md)).** Combines five reviewed, CASMI-verified `KEEP` components: `deep_reach` ([record](../results/track3_deep_reach/README.md)), `flare_10_6_10` Stage-1 wide pre-filter ([record](../results/track2_deep_reach_wide/README.md)), `glyco_recomb` ([record](../results/track2_glyco_recomb/README.md)), leak-free COCONUT 2.0 6,200-transform 1-cut `mmp_edit` (`+36/307` disjoint `np_0_4` rescues, [record](../results/track2_mmp_edit/README.md)), and zero-prior 35-feature monotone `LocalIsomerSpecialist` ([record](../results/track2_local_isomer_reranker/README.md)). Combined `dev04` LAO (`74,121` pairs, `H_top1=0.0000`, `KEEP`): `np_annotated Net@25%=+0.0236 [+0.0219, +0.0254]` (`Hit@25 46.40%`, `twins +0.0238`), `enveda_0_4 +0.0331` (`Hit@25 65.48%`), `dev_pubchem_only +0.0077`, `dev_0_4 +0.0132`. Locked external CASMI (`H_top1=0.0000`): `deep_reach_wide+Specialist` `CASMI 2022 all +0.0017 [+0.0006, +0.0028]` (`annotated +0.0026`, `pubchem_only +0.0006`), `CASMI 2017 all +0.0068 [+0.0042, +0.0097]` (`twins +0.0077`); `mmp_edit` `CASMI 2017 +0.0062` (`+0.0018 [+0.0005, +0.0033]` paired over `deep_reach`). Submitted on the order stack as `59258970` on 2 December 2026: **`0.491`** on the public board, `+0.004` over the same order stack with Track 2A (`59236448`, `0.487`) and `+0.003` over `0.488`. Both differences are inside the board's noise. **Reach v3 Tiered Placement (Idea #15) merged on 3 December 2026 (`0ab94ddd`, profile [`wave_d_s4_t1a_v2_t1c_reach_v3.json`](../profiles/wave_d_s4_t1a_v2_t1c_reach_v3.json), [record](../results/track2_reach_v3_placement/README.md), submitted as `59285152`, scored `0.489` vs `0.491` within `0.030` noise):** adds guarded place-2/3 tiers (`H_top1=0.0000`), refit specialist with exact pure-NumPy `monotone_hgbr.json` (`0.0` parity), dev04 nested OOF `np_annotated +0.0045 [+0.0036, +0.0054]`, `enveda_0_4 +0.0072 [+0.0047, +0.0101]`, and locked CASMI `stop_rule = PASS` (`CASMI 2022 all +0.0022` / `annotated +0.0046`, `CASMI 2017 all +0.0122`, lower Cond A harm on both). Combined `#19+#22+#29` on top of `#15` read `INCONCLUSIVE` (`< +0.001`, [record](../results/track2_reach_combined_eval/README.md)). **Weak-query Stage-1 pool routing (`#30`) and Formula-3 pass (`W6-C`) were not kept (3 December 2026, `DROP`, [record](../results/track2_weak_stage1_formula3/README.md), graveyard `weak-stage1-routing-and-formula3-03dec`):** nested OOF routing to `v3` or `live U v3` read `+0.00002` / `+0.00000` (`refit` `+0.00027`, `dirs DROP −0.0006`), and live `window5_prior_ppm` Top-2 already covers 4 of the 7 Enveda cube `wrong_formula` misses, leaving only 3 disjoint `np_0_4` Stage-1 hits at Formula #3. **Negative-mode / cross-adduct parent grounding and `maxCuts=2` COCONUT MMPs (`W6-D`) were not kept (3 December 2026, `DROP` at 0-CU Stage-1 kill-test, [record](../results/track2_mmp2_neg_grounding/README.md), graveyard `w6d-mmp2-neg-grounding-03dec`):** `0/18` Enveda and `0/3` TIMS Bench `not_generated` rescues across all 4 grounding variants (`17/21` have zero 1-step reference parent under any adduct) and `0/21` genuine 2-cut di-substituent MMPs. **Adaptive `kmax`, multi-family convergence margin discount, and SMARTS sugar/acyl `NLC` (`W6-B` + `#31`) were not kept (3 December 2026, `DROP`, [record](../results/track2_adaptive_kmax_nlc/README.md), graveyard `w6b-adaptive-kmax-conv-nlc-03dec`):** nested OOF vs Reach v3 read `−0.0000` (B1 adaptive `kmax`), `+0.0002` with `dirs DROP −0.0006` (B2 convergence discount), `+0.0001` / `enveda_0_4 −0.0003` with flat OOF AP `0.7253` (B3 `NLC`), and `+0.0004` with `dirs DROP −0.0006` (B4 combined). **Scaffold-conditioned `DiffMS` / `MADGEN` graph diffusion (`#32`) was not kept (3 December 2026, `DROP` at 0-CU CPU kill-test, [record](../results/track2_diffms_scaffold/README.md), graveyard `w7b-diffms-scaffold-03dec`):** `100%` (`3/3`) of 50-mol smoke hits were MassSpecGym `train` memorization (`79.8%` Enveda / `88.2%` TIMS overlap), whereas truly unseen Condition B recall was `0/36` (`0.00%`, mean best Tanimoto `0.085`). **Offline Pickaxe Top-20 MetaCyc 1-step enzymatic virtual index (`#33`) was not kept (3 December 2026, `DROP` at Phase 2 nested OOF vs Reach v3, `1.04 CU`, [record](../results/track2_pickaxe_enzymatic/README.md), graveyard `w7a-pickaxe-enzymatic-03dec`):** passed Stage-1 kill-test (`10/18` raw `a2_18`, `5/18` Top-4/6) and added `+55` disjoint Condition B Top-6 hits on `np_0_4` (`+7` Enveda, `+2` TIMS, `+46` Public NP; `15,691` Stage-2 pairs), but regressed Reach v3 in 5-fold nested OOF (`pickaxe_k4` `np_annotated −0.0013 [−0.0021, −0.0006]`, `enveda_0_4 −0.0034`; `pickaxe_k6` `−0.0042` with `dirs DROP`) because ungrounded enzymatic candidates carry a `15:1`–`24:1` Stage-2 neural decoy-to-hit ratio above `max_known_sp` (`1/9` on Enveda+TIMS). |
| **6. Orthogonal CHO models (`FLARE-Cross` & Waves 1–4 CHO queue)** | Bidirectional Peak-to-Bond/Atom Cross-Attention (`FLARE-Cross`) plus Deep Research CHO ideas (`aglycone_glyco`, `bpi_snr`, `iceberg_na`, `diff_reranker`, `fragnnet_bench`, `subformula_stoich`, `multispec_setformer`, `batch_ttt`). | CHO. | **All closed & archived in [`graveyard.jsonl`](graveyard.jsonl) (zero `KEEP` on `wave_d_s4_t1a`).** `FLARE-Cross v2` (`3.1 CU` L4, [record](../results/track3_flare_cross/README.md)): `DROP` (`enveda_0_4 -0.0060`, unfreezing on 120k sim drifted backbone `-0.0668`). `diff_reranker` (`~1.0 CU` T4, [record](../results/track3_diff_reranker/README.md)): `DROP` (`np_cho -0.0030`). `fragnnet_bench` (`0 CU`, [record](../results/track3_fragnnet_bench/README.md)): `DROP` (`96.9%` DAG truncation on `>500 Da` CHO). `iceberg_na` (`0 CU`, [record](../results/track3_iceberg_na/README.md)): `DROP` (`5/5` folds `w=0.0`). `subformula_stoich` (`2.04 CU` T4, [record](../results/track3_subformula_stoich/README.md)): `INCONCLUSIVE` (`5M` MLP `0.1210` CHO MRR, `5/5` folds `w=0.0`). `multispec_setformer` (`0.47 CU` T4, [record](../results/track3_multispec_setformer/README.md)): `DROP` (frozen-embedding pooler `r=0.8609` with `ens4`, `np_0_4 -0.0016` to `-0.0079`). `batch_ttt` (`0 CU`, [record](../results/track3_batch_ttt/README.md)): `INCONCLUSIVE` (`np_0_4 -0.0003`, `enveda_0_4 -0.0028`). `aglycone_glyco` ([record](../results/track3_aglycone_glyco/README.md)) and `bpi_snr` ([record](../results/track1_bpi_snr/README.md)): `INCONCLUSIVE`. `multispec_joint_channel` (Idea `#35`, `ens4` + `FLARE v2` `44.41%` share, `0 CU`, [record](../results/track3_multispec_joint_channel/README.md), graveyard `multispec-joint-channel-03dec`): `DROP` at 0-CU CPU kill-test (`enveda_0_4 nolib +0.0005`, `np_cho +0.0005`; even the joint `44.41%` best-single-spectrum oracle reads `enveda_0_4 nolib +0.0011` / `noref −0.0019` and `np_cho noref +0.0161 < +0.020`). |

## 9. How to run and judge an experiment

The rules are in [AGENTS.md](../../AGENTS.md). This section lists the tools. Each tool's own help is the reference.

- **Live state:** `.venv/bin/python scripts/swarm_status.py show` prints the claims, the recent judged runs, the disk
  and the dead-end rules. `git --no-optional-locks worktree list` and `.venv/bin/python -I pipeline/paths.py` show the
  worktrees and the built inputs.
- **A worktree and a claim:** `scripts/new_worktree.sh <name> --track <track> --hypothesis "<claim>" --owns "<paths>"`.
- **Tests:** for a change of code, `scripts/run_tests.sh fast` while you work and `scripts/run_tests.sh full` before
  a review. A change of documents and records alone needs no run of the test suite. Do not run bare `pytest` beside
  other agents: the script gives each run its own temporary folder.
- **The judge** (`pipeline/evaluation/judge.py`; its docstring and `--help` hold the commands). Do not grade a
  change with a script of your own.
  - `cube` scores a change of weights, cutoffs or combiners on the frozen feature cube in seconds. Use `--tier dev04`
    for a verdict.
  - `dirs` scores the output folders of a live run. A change to the candidates, the formulas, the shortlist, the
    library or a scorer needs it, with a live baseline run beside it.
  - `lao` is Track 2's gate.
  - `--out-json <path>` writes the run's record. Commit it with the experiment.
  - The verdict rules are the function `decide_verdict`. The judge also prints report-only slices that the verdict
    does not read: `np_cho`, `np_chno`, `np_cho_light_le348`, `np_cho_heavy_gt348`, `enveda_cho`,
    `np_both_polarities`, `np_single_adduct`.
  - CASMI 2022 transfer and CASMI 2017 stay locked. The judge reads them once, for a finished change, and only with
    a fresh reviewer's `PASS` record (`--casmi-locked --reviewer-pass-record <path>`). Never fit or tune on them.
- **Pre-review gate & shared cube hooks:** before requesting an independent review, run `.venv/bin/python scripts/preflight_branch.py` and obtain exit code `0`. For `judge.py cube --hook` scripts, import `pipeline/evaluation/cube_hooks.py` (`shortlist_mask`, `shortlist_zscore`, `apply_variance_locked_channel_blend`, `apply_conditional_pubchem_blend`) instead of copy-pasting hook code.
- **A reviewer writes nothing.** [AGENTS.md](../../AGENTS.md) has the recipe to brief it with (`python -B`,
  `--no-log`, its own pytest folder).
- **Faster live runs:** `stage.run(..., extra_hides=...)` writes `noref`, `twins` and `nolib` in one pass. The
  simulation stores and the FLARE score cache in the main checkout's `build/` are found without a flag and are
  read-only; a miss writes to your own `build/`. `stage.changed_seed_molecules(dir_a, dir_b, top_k=5)` lists the
  molecules whose top candidates changed between two runs.
- **Options:** declare each new option once in [`pipeline/config.py`](../config.py), and set it with
  `--profile <name> --set KEY=VALUE`.
- **Keeping the result:** [AGENTS.md](../../AGENTS.md), "Keeping an improvement, and the record of one that failed",
  says what goes to `main` and in what order. `.venv/bin/python scripts/swarm_status.py worktree-audit` says which
  worktrees are safe to remove. It reads the files that git does not track and what `main` reads, not git alone. It
  does not judge a branch with a live claim, so release the claim first.
- **When a new best model lands on main:** register its channels in a writable copy of the cube
  (`dev04_cube.py register-channel`), freeze its baseline (`judge.py freeze-baseline`), install that cube read-only in
  the main checkout's `build/`, and write the weakness map again.
- **GPU:** the rule on who may allocate is in [AGENTS.md](../../AGENTS.md); the operating guide is
  [COLAB_OPERATIONS.md](../results/simulator_timstof/COLAB_OPERATIONS.md). Record each Colab session in the worker's
  claim (`swarm_status.py heartbeat --branch <name> --colab-session <session>`). Each worker uses its own `--config`
  file, so the claims are where the coordinator counts the swarm's sessions.
- **Kaggle:** the steps are in [deploy/README.md](../deploy/README.md). Before a submission, run the notebook with
  `--commit-smoke-n 20` and check the file with `submission.check(parse=True)`. Every submission needs the user's
  approval.

## 10. Where things are

| What | Where |
|---|---|
| The rules, the evaluation lock, the model-health gates, how a result is kept | [AGENTS.md](../../AGENTS.md) |
| The current best model, its checkpoints and options | [CURRENT.md](../CURRENT.md), [`wave_d_s4_t1a_t2a.json`](../profiles/wave_d_s4_t1a_t2a.json), [`wave_d_s4_t1a_reach_v2.json`](../profiles/wave_d_s4_t1a_reach_v2.json) |
| How the pipeline got here | [HISTORY.md](../HISTORY.md) |
| Every submission and its score | [SUBMISSIONS.md](../deploy/SUBMISSIONS.md) |
| The board probes | [board_probes/README.md](../results/board_probes/README.md) |
| How board forecasts have failed | [forecast.md](../results/evaluation/board_moves/forecast.md) |
| The weakness map | [weakness_map/README.md](../results/weakness_map/README.md), `pipeline/evaluation/weakness_map.py` |
| The local diagnostics of 30 November 2026 | [local_diagnostics_2026-11-30/README.md](../results/local_diagnostics_2026-11-30/README.md) |
| The records of the experiments on branches that were never merged | [unmerged_branch_records.md](../results/unmerged_branch_records.md) |
| The failure study of 19 November 2026: why the spectral models prefer a wrong isomer | [models.md](../results/failure_study/models.md), [spectrum.md](../results/failure_study/spectrum.md), [cases.md](../results/failure_study/cases.md) |
| The dead ends | [graveyard.jsonl](graveyard.jsonl) |
| What data and models are permitted | [other_data.md](../../other_data.md) |
| The record of the S4 fixes | [forensic_0cu/README.md](../results/forensic_0cu/README.md) |
| The prompt for a swarm's coordinator | [swarm_coordinator_prompt.md](swarm_coordinator_prompt.md) |
