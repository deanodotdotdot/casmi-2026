# Session handoff, 3 November 2026: the review session and what it left

> Historical session record. Current policy is [POLICY.md](../../POLICY.md); instructions and authorization below belong to the original session.

For whoever continues, in this session or another. Every number names its file. The review itself is
`docs/evaluation/rankers_review.md`; this page is the state after it.

## 1. What happened, in order

1. `docs/handoff/rankers_review_handoff.md` was reviewed. The findings (`docs/evaluation/rankers_review.md`): the re-ranker trains on
   labels that cannot occur on the hidden test (every answer tier A, documented, biology-linked); the leakage-clean
   tier-1 subsets are mostly would-be-3 molecules whose class-2 reading is not test-like; tier 1 had become a selection
   set; the public board was over-read. Two feature-space emulations showed regrouped training lifts the regrouped
   reading by about +0.16.
2. Merged into `main`, each after a review by a separate agent, in this order:
   - `rankers-realistic` (`a2981cb`): the held-out final slice `benchmark/frozen/final_slice_t1.txt` (488 molecules,
     a seeded 30% of would-be A and B), `rankers/realistic.py`, the readers headlining the realistic readings on the
     dev set, `--final` records and `results/rankers/final_reads.log`; combined3 stays over combined4.
   - `rankers-regroup` (`e45db67`): tier-2 retier tables through the real retier path, regrouped lists as extra
     class-2 training queries (`rankers/stack.py --retier-train`), runs R0 to R4 (`results/rankers/regroup/README.md`).
   - `benchmark-hygiene` (`e6ef354`): the six external-review findings (`results/benchmark/hygiene/README.md`):
     visible-only reference counts for the anchor, identical query spectra masked under every condition with tier 2's
     tables rebuilt, per-fold frag2 loss tables, PubChem alias keys hidden under class 3 and excluded from the
     contrastive negatives (S5's class 3 is now exactly 0), one guess per metric key at serving, genuine tier-B targets
     counted (24, too few).
   - Two speed-up commits by another session (`481f994`, `f3e4ba0`): batched fragment matching, vectorised
     fingerprints, key-cache reuse; main has an exact-equality test for the fragment path.
   - `rankers-regroup2` (`54100c1`): the resample-style tier-1 regrouped table, both regrouped readings in every
     reader, the regrouped combined3 rerun (`results/rankers/regroup2/README.md`), the class-1 guard measured and not
     adopted.
   - `rankers-twostage` (`256d942`): `predict/adjust.py`, a second-stage GLACIER adjustment; two iterations, neither a
     candidate (`results/rankers/twostage/README.md`); nothing registered.
3. `rankers-scope` (`30d5b0f`, integrated through `integrate-scope`): S4's first N keys and GLACIER's G as variant
   parameters (defaults unchanged), the `_top300` tables and scorers, the two scope variants, no guess without a metric
   key at serving (`results/rankers/scope/README.md`).
4. The submission (`dfb97de`): the skew certification on the merged tree (0 molecules differing), the dry run
   (placeholder 1.0 in 1,010 s at 4 CPUs), kernel v15 (5,857 s on Kaggle), submission 57945146, **public 0.387**: +0.028
   over combined3 and +0.107 over S5; the reading in `results/kaggle/README.md` ("The reading of 3 November 2026")
   puts the implied tier-B share near 0.16, inside the noise floor's 0.02 to 0.30.

## 2. The models

| method | what | reading against combined3 on the GLACIER-clean dev set | status |
|---|---|---|---|
| `merge_rerank_combined3` | frag2 + GLACIER + analogue in one re-ranker, 699 clean molecules | the reference; public 0.359 | final 1 |
| `merge_rerank_combined3_regroup` (C2) | the same plus regrouped copies at 20% of the class-2 weight, counts kept, 798 rounds | regrouped +0.153 (kept) / +0.143 (resampled), would-be A +0.001, class 1 (refs >= 1) −0.009; expected board +0.028 [+0.021, +0.037] at a tier-B share of 0.2 | the candidate final 2; skew 0 on its branch |
| two-stage (`predict/adjust.py`, unregistered) | trees on all 3,172 with frag2 + analogue + regrouped copies, GLACIER as a pairwise second stage | regrouped +0.148, would-be A −0.015, class 1 −0.018; expected +0.022 at 0.2 | not a candidate; code kept |
| `merge_rerank_combined3_top300` (S0) | combined3's recipe with S4's first 300 keys scored and GLACIER on same-formula groups among the first 100 | regrouped +0.061 / +0.077, would-be A −0.003, class 1 −0.004; expected +0.012 at 0.2 | registered; skew 0 |
| `merge_rerank_combined3_regroup_top300` (S1) | the regrouped recipe (resampled counts) at the same scope | regrouped +0.202 / +0.216, would-be A −0.016, class 1 −0.007; expected +0.036 [+0.027, +0.045] at 0.2 (`results/rankers/scope/candidates_vs_combined3.md`) | **submitted 3 November: kernel v15, submission 57945146, public 0.387** |

The regrouped reading now comes in two forms, "counts kept" (`build/merge/rerank_t1_retier.parquet`) and "counts
resampled" (`rerank_t1_retier_resample.parquet`); the expected-board term is their mean.

## 3. Rules in force

- **Readings:** every tier-1 number is on the dev set (tier 1 minus the final slice). The slice is read only through
  `--final`, to its own `_final` records, and every read is logged in `results/rankers/final_reads.log` (two reads so
  far, both code checks). Headline readings are class 1 over molecules with references, class 2 over would-be A and
  would-be B, and the regrouped B readings; would-be-3 molecules have no class-2 reading.
- **The second final** (the user's decision of 2 November): the registered candidate with the highest expected board
  delta against combined3 at a tier-B share of 0.2 (p1 0.19, p2A 0.28), tie-break at 0.3, within 0.03 of combined3 on
  would-be A and class 1 and within 0.01 on tier-2 out-of-fold plain rows. Rules are written and committed before the
  read they govern.
- **Compute (amended 4 November 2026):** no process, thread or memory caps and no watchdog kills; the user lifted them
  after they killed runs. The footprints to plan around are in AGENTS.md. Still: never an `until ... pgrep` wait loop;
  `data/` untrusted; never a devbox; GPU or Modal only on the user's decision. The earlier text: at most 12 processes or threads per job (raised from 4 on the evening of 2 November), one heavy job per
  worker; never an `until ... pgrep` wait loop; `data/` untrusted; never a devbox; GPU or Modal only on the user's
  decision.
- **Kaggle:** one submission authorised after the phase resolves, with the best integrated variant; the lock workflow
  of `rankers/README.md`; the skew check must be rerun on the merged `main` before the push, because the serving code
  changed after the branches' own checks.

## 3b. The physics phase (3 November, after the submission)

Three builders extended the evidence that had transferred best, each stacked on the submitted recipe S1 and read
against it on the GLACIER-clean dev set under the second-final rule; all three are merged as code and records
(`c4c4323`, `2afbfff`, `beda590`), nothing is a submission candidate:

| branch | what | expected board delta at a tier-B share of 0.2 | outcome |
|---|---|---|---|
| `glacier-conditions` | `glacier2`: the checkpoint's adduct and energy capability measured (it trained on [M+H]+ and [M+Na]+ only); fixed 35 eV kept by the rule; negative mode by a proton shift; [M+K]+ direct | +0.0040 [+0.0001, +0.0083], all on molecules it reads like `glacier`; tier-2 out-of-fold class 2 −0.012 | adopted by its rule, registered as `merge_rerank_combined3_regroup_top300_glacier2` and marked NOT A SUBMISSION CANDIDATE (`results/rankers/glacier2/README.md`) |
| `iceberg` | ICEBERG (FOAM's MassSpecGym checkpoints, eligibility established from the publisher's configs and checksums) as a second simulator | −0.0009 [−0.0072, +0.0052]; its cosines correlate 0.92 with GLACIER's | not adopted (`results/rankers/iceberg/README.md`) |
| `frag3` | the fragmentation scorer's four recorded next steps; better one column at a time (within-group AUC 0.786 against 0.776) | added beside frag2 −0.0009; in place of frag2 −0.0022; RDA and pairwise columns only −0.0040 | not adopted (`results/rankers/frag3/README.md`) |

What it says: the recipe's physics evidence is saturated at this training set; every added column family pays on
would-be A about what it gains on the regrouped reading. Side findings: `rankers/folds.py` named a path in a removed
worktree (fixed, with a test); `PYTHON_CPU_COUNT` is inert on this venv's Python, so every job passes its worker count;
GLACIER's simulations reproduce bit for bit only on 4 threads.

**The ranker re-read (branch `ranker-b75`, 3 November):** `final30B75` rebuilt through the current recipe at scope
300 (the shelved branch merged, tagged tables, 42,122 new GLACIER simulations) and read against S1 under the
second-final rule: regrouped +0.040 (kept) / +0.047 (resampled), would-be A −0.016, class 1 +0.001; expected board
delta +0.0044 [−0.0017, +0.0105] at a tier-B share of 0.2. Not adopted; nothing registered
(`results/rankers/b75/README.md`, `decision.md`). Against combined3 it reads +0.041 where S1 reads +0.036.

**What the day established:** four independent attempts on top of the submitted recipe (ICEBERG, frag3 twice,
glacier2, the retrained ranker) each landed within ±0.005 of zero on the board's scale, every one trading a regrouped
gain against a would-be-A loss. The recipe is at the ceiling of its training set: anything with GLACIER in the trees
trains on the 699 molecules GLACIER never saw. The levers left are the ones that change that set or the pool: a
leak-free simulator or fingerprint model retrained with the benchmark held out (GPU), and candidates for molecules
outside every database (class 3, about a third of the test, scoring 0 for everyone).

## 4. Next steps

1. **Finals on Kaggle** (the user's choice): S1 (public 0.387, the bet on a tier-B share above about 0.03) and
   combined3 (0.359, the safe bet near zero). The two are the natural pair; the rule in section 3 chose S1.
2. The regrouped recipe with counts kept at scope 300 was never trained (C2 won at scope 100 by +0.003 over the
   resampled one); one stacked run plus a skew check if a third candidate is wanted.
3. The platform drift: on the placeholder, the kernel (Linux x86-64) and the dry run (macOS arm64) agree on every
   first guess but 158 of 400 lists differ below rank 1 (`results/kaggle/v15/kernel_vs_dry_run.json`); untraced,
   probably float differences in the embeddings; worth a look before relying on benchmark tails.
4. Then the handoff's remaining items in order of evidence: retrain scorers or a fingerprint model without the
   benchmark molecules (GPU, the user's call); candidates for molecules in no database.

## 5. Loose ends, all documented, none affecting correctness

- `results/rankers/combined3_regroup/stack.json` and `build/rankers/regroup/oof_combined3_regroup.parquet` are the old
  R1 model's, while the label now resolves to C2's trees (`results/rankers/regroup2/README.md`); the regroup branch's
  own compare command would pair them wrongly if rerun.
- Unregistered exports under `predict/rerank_model_*.json` ship in `code.zip` (about 20 MB in all).
- `rankers/compare.py` and `rankers/report.py` read only the kept regrouped table; `rankers/regroup.py compare` has no
  dev mask without `--keep-ids`.
- The twin mask's 1e-4 tolerance hides three single-peak pairs that may be distinct acquisitions; the 110 cross-molecule
  identical peak lists are left for the next clean build; the cleaning's dedup misses identical cleaned peaks because
  both of its tests quantise m/z at 0.01 Da (`results/benchmark/hygiene/README.md`).
- MIST has no evidence on the realistic groups; genuine tier-B training molecules number 24.
