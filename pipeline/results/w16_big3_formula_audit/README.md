# Wave 16 Big Swing 3: formula and adduct recall audit

Production decision: **HOLD all wiring.** The formula cut already retains almost all natural-product truths. Raw M2 TIC and the tested cross-adduct consensus do not improve the nested OOF selection. Parent evidence can change blind formula rank, but a full generated-candidate MRR gain is not established. The unweighted, isolated novel-formula proposal is the priority for a further live-generation check.

This is a 0.0-CU CPU audit. Production formula code, isomer stage and config are unchanged. This is an incremental formula experiment; the downstream replay is conditional on the cached known pool, not a full-stack result vs 0.492. No board-score forecast is made.

## Exact shipped formula chain

All 3,370 dev queries are read with `is_dev04 == True` and folds 0–4 at read time. Other per-query files use those verified molecule IDs in Arrow predicates. The scorer uses 15 ppm, the +1.45 ppm timsTOF correction, `window5_prior_ppm`, A=4.8, min_share=1.4e-5, cap 100 and cap 250 at >=500 Da. Indexed mass search is the full physical enumeration followed by the shipped index-key restriction. Seven independent full-enumeration cases verify the same candidate set. The actual files are `score.py` and `spectra.py`; this checkout has no `scorer.py` or `features.py` under formula_rank.

| Dataset | N | Rank 1 | Top 3 | Top 5 | Surviving cut | Dropped | Survives, rank 2+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 142 (84.52%) | 155 (92.26%) | 161 (95.83%) | 168 | 0 | 26 |
| TIMS Bench plant standards | 17 | 16 (94.12%) | 16 (94.12%) | 17 (100.00%) | 17 | 0 | 1 |
| Public natural products | 844 | 619 (73.34%) | 723 (85.66%) | 763 (90.40%) | 838 | 6 | 219 |
| GNPS timsTOF stress | 2341 | 1095 (46.77%) | 1547 (66.08%) | 1736 (74.16%) | 2232 | 109 | 1137 |

One GNPS query has no usable neutral truth formula. It remains a miss in the full denominator and is reported as truth unavailable, not as evidence of a naturally novel formula. No valid truth formula in this dev set is naturally absent from the formula index; Condition C below is induced Leave-Formula-Out.

The score error is true_llr minus top1_llr, with null for unscored truths. The JSON reports its mean, median and scored denominator, separately from recall. Every dataset is split by <=250, 250–350, 350–500 and >500 Da; adduct subsets overlap and include [M+H]+, [M-H]-, [M+Na]+, [M+CH2O2-H]-, multi-adduct and dual-polarity. See `analysis.json` and `molecule_audit.json`.

## Board strata

These are the formula stage outputs before the board's structure/annotation perturbation. Class labels identify the later board regime; they do not change the upstream molecule's measured spectra. The standard 20 dev_2_3 draws produce 8,000 episodes from the 1,175-query primary pool. Episodes repeat queries. Paired intervals use congener clusters, not independent episode sampling.

| Stratum | Episodes | Rank 1 | Top 3 | Top 5 | Surviving cut |
|---|---:|---:|---:|---:|---:|
| Class1_twins | 1600 | 80.69% | 90.69% | 96.19% | 100.00% |
| Class2A_coconut | 1760 | 79.72% | 90.28% | 94.66% | 99.43% |
| Class2B_unannot | 1600 | 64.44% | 77.12% | 82.38% | 93.88% |
| Class3A_1hop | 1840 | 46.68% | 61.25% | 65.60% | 87.83% |
| Class3B_cluster | 1200 | 49.08% | 65.67% | 70.08% | 90.67% |

`boardsim_formula_paired.json` gives Rank-1, Top-3 and cut changes and 95% intervals per class, plus Class 2B/3A/3B feature discrimination. Formula errors before candidate generation are distinct from candidate deletion, pre-shortlist loss and Stage-2 rejection.

## Adduct evidence

All 6,975 dev spectra have a supported adduct label. There is no independent adduct ground truth or shipped adduct classifier to score. Label validity and formula-implied mass/label agreement are measurable proxies, not adduct assignment accuracy. `adduct_labels.json` records strict mass inference with the tokenizer's proton/deproton fallback disabled; `adduct_hypotheses.record.json` gives counts by dataset.

The joint mass-hypothesis check covers 1,085 multi-adduct queries. It tries all competition adducts of each view's measured polarity and requires at least two supporting views with strictly better support than the supplied labels. It proposes alternatives for 798 queries and recovers **0 additional true formulas**. This rule produces decoys without a demonstrated adduct rescue.

## Prototype protocol

Five outer folds are assigned to connected Morgan-2048 T>=0.72 clusters. The fixed nonnegative weight grid is 0, .05, .1, .25, .5, 1, 2. Each outer fit chooses its weight from inner cluster holdouts; all features are fixed physical computations, so there is no feature model fitted on inner training labels. A training-fold Rank-1 loss makes a weight inadmissible. TIMS Bench is entirely excluded from fitting, and clusters assigned outside dev_2_3 are excluded from fitting. The outer test labels never select the weight. Known formula-score mean and spread are preserved; database/literature priors are not refitted.

M2 uses the existing exact parent-constrained tokenizer, 15 ppm / 2 mDa, M2 grammar, up to 64 fragment peaks below precursor-1.5 Da, and linear TIC on assigned peaks. The final cross-adduct feature removes the permitted carrier from each Top-4 assignment, checks its predicted ion mass, and requires the same neutral fragment formula in a different adduct family. It adds shared-fragment TIC to MS1 view support. Four physical controls verify proton/sodium, dual-polarity, same-adduct exclusion and mismatched fragments. Only the blind first 30 scored formulas are measured; every other formula is unchanged. Truth lies in that fixed feature slate for 3,175/3,370 queries. Discrimination is conditional on this coverage; OOF recall keeps all 3,370 denominators. The raw coverage-only multi-view ablation is preserved in `raw_view_consensus.analysis.json` (pair AUC 0.4959, all weights zero). The final table's multi-view global AUC includes single-adduct queries with neutral AUC 0.5; the class discrimination record restricts that feature to eligible multi-adduct queries.

| Upgrade | OOF result | Recommendation |
|---|---|---|
| m2_tic | all five weights = 0; mean conditional pair AUC 0.5301 | DROP this raw additive feature |
| multi_view_consensus | all five weights = 0; mean conditional pair AUC 0.5202 | DROP this raw additive feature |
| Spectral parent + delta evidence | Rank-1 change +0.007122, CI [0.003187979364870302, 0.013169800728035636], +26/-2 on 3370 queries; weights [0.0, 0.0, 0.0, 0.0, 0.1] | DROP unconditional known-formula reranking under the strict zero-loss formula gate; both losses are GNPS |

## Unfiltered parents and Condition C

The spectral arm covers all 3,370 queries and all masses, including queries with known formulas. It uses pinned retriever commit b240cc36, 513,366 measured/GLACIER parents with 488 protected keys removed, binned fragment/neutral-loss prefilter followed by exact modified cosine and hybrid Top-25. It drops the one-step delta gate but retains |delta mass|<=200 Da. Self, full-shortlist keys and T>=0.72 congeners are excluded. This audit independently verifies every retained parent's Morgan similarity and protected-key exclusion.

The 89 formula deltas are the 88 historical VNP/glyco deltas plus zero. Proposals are scored with the same penalized formula LLR as known formulas. The separate H1 FP retrieval comparison covers 1,242 shared queries and has no mass gate. Its Condition C results are **not evaluated** because its query encoding used a pre-mask blind Rank-1 formula.

For strict spectral Condition C, the true formula is removed from known candidates **and same-formula parents are removed**. A formula can reappear only through a blind parent+delta proposal. This uses a fixed Top-25 list after masking, without refilling, so truncation is conservative. No C label selects a proposal score or learned weight.

The fixed, unweighted proposal-only rule recovers 1379/3370 Rank-1 formulas (40.92%), 1709/3370 Top-3 scored formulas, and 1379/3370 formulas admitted for generation. The generation gate admits at most two novel formulas and requires their LLR to exceed the best known LLR. Condition A has +0/-0 Rank-1 changes. A per-query check finds 0 top-formula changes, 0 truth-rank changes and 0 cut changes across all 3370 queries (`proposal_only_invariance.json`). The JSON includes every mass/adduct/dataset breakdown and the separately nested selected-weight C result.

Priority: **GO to an isolated live-generation check of the unweighted novel-formula proposal; HOLD production wiring.** Formula recovery is not exact structure generation, placement or MRR. The current profile already has a >=350 Da novel-formula rescue, so these absolute Condition C numbers are not an incremental gain over that existing rescue. A fair next check must compare against that rescue and regenerate candidates with the same strict exclusions.

## Downstream impact and T21

`downstream.json` replays the known-candidate wave_d_s4 pool in noref, twins and nolib and the standard board annotation masks/strict candidate deletions. The cut is recomputed, priors and neural scores remain fixed, and the original neural shortlist is cached. Class 3 has no generated candidates in this replay. It cannot measure structures from a newly admitted formula. This is a conditional sensitivity reading, not a live pipeline or clean 0.492 result.

- m2_tic: noref MRR delta Enveda +0.00000000, TIMS Bench +0.00000000, dev04 +0.00000000; board conditional delta +0.00000000 (CI [0.0, 0.0]).
- multi_view_consensus: noref MRR delta Enveda +0.00000000, TIMS Bench +0.00000000, dev04 +0.00000000; board conditional delta +0.00000000 (CI [0.0, 0.0]).
- parent_h1: noref MRR delta Enveda +0.00000000, TIMS Bench +0.00000000, dev04 +0.00000530; board conditional delta +0.00000000 (CI [0.0, 0.0]).
- parent_spectral: noref MRR delta Enveda +0.00000000, TIMS Bench +0.00000000, dev04 +0.00000000; board conditional delta +0.00000000 (CI [0.0, 0.0]).

On the saved T21 Enveda+TIMS misses, the fresh baseline covers 18/24 Tier 3A formulas at Rank 1, versus historical 17/24. That one is baseline drift, not an upgrade gain. Spectral parent evidence adds 0 incremental Tier 3A and 1 Tier 3B Rank-1 formula unlocks. `t21_unlocks.json` separates historical coverage, fresh-baseline drift and new unlocks. T21 saved only aggregate records for the 100 GNPS misses, so no exact per-query unlock count is invented for that historical sample.

No full live structure-MRR gain, new Class 3 hit count, hidden-board gain or official judge KEEP is claimed. No production change is proposed from these conditional readings.

## Reproduction and verification

Run `bash pipeline/results/w16_big3_formula_audit/run_all.sh` from this worktree. It caps workers at four, sets OMP/BLAS/Numba threads to one, and invokes every data script with nice -n 10 and python -I. The H1 comparison and spectral pool inputs live in the preserved peer worktrees; their paths, pinned code hashes and result hashes are in the records. The full spectral driver extracts source from the pinned Git object into ignored local artifacts; it writes no peer or main files.

`verification.json`: 3,370 saved baseline/cut replays, 20 candidate permutations, 100 score-scale checks, 100 absent-formula controls, 20 cluster-disjoint outer fits, seven independent enumeration checks, and three denied-path tests pass. `downstream.read_guard.json` reports zero forbidden reads, zero missing row predicates and no unresolved sources. No checkpoint is trained or loaded by this audit. Protected identities are used only through identity.load_protected(). The shared H1/spectral retrievals are inputs, not model-health claims.

The initial slow run was profiled: NumPy membership hashing used 6.90/7.02 seconds for one query; exact M2 took .018 seconds. The final code uses exact binary search in the sorted formula index. Resume keeps completed query records; timing fields therefore include mixed cold/warm runs. Per-query NPZ artifacts and their hashes/sizes are retained in this worktree and listed in `artifacts.record.json`. Do not remove the worktree until their consumers are finished.

## Proposed graveyard entry for the integrator

```json
{"id": "w16-big3-raw-m2-consensus-07dec", "date": "2026-12-07", "track": "track2", "idea": "Raw exact-M2 TIC and multi-adduct shared-neutral-subformula TIC/mass consensus as additive formula rerankers", "verdict": "DROP", "evidence": "Nested cluster-disjoint dev04 OOF selects weight zero in all five outer folds for both arms; global pair AUC 0.5301 and 0.5202; no conditional MRR gain; 0 new true formulas from joint mass reassignment.", "why_failed": "Raw explained TIC does not price accidental subformula matches; the shipped chance-corrected formula LLR already uses MS2 evidence.", "rule": "Do not wire these raw additive TIC/consensus features into formula_rank without a new leak-free discriminative signal and zero regression.", "ref": "pipeline/results/w16_big3_formula_audit/analysis.json"}
```

> **Scope disclosure (added at merge per `rev-fable-big3` #90):** `boardsim_ac` evaluated `dev_2_3` only; the full `dev04` audit scored every fold `0–4` molecule, including those in the 420 `sealed_1_3` clusters, which were excluded from weight fitting only. These `dev04` readings are not a sealed-clean read.
