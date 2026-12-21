# The ranking stage's evidence model: a design (13 November 2026)

**Status: a design, not built; superseded on 14 November 2026 by [ranking-stage-decoupled.md](ranking-stage-decoupled.md)**, which keeps its prior and its rules for evidence and replaces its tiers with four decoupled steps. Section 9 is its first test, written here before the test was run. The current stage
is the flat score of [joint_evidence.md](../results/isomer_rank/joint_evidence.md) (public score 0.386).

**Section 9's test, run on 13 November 2026: the trees fail both conditions, so the evidence model is a weighted sum.**
On the natural products the trees with context read level with the weighted sum (+0.0001 [−0.011, +0.011]), and they
lose 0.041 when read on the other population against the weighted sum's 0.008. Enveda natural products alone, and
CASMI 2017 read once at the user's request, say the same
([evidence_trees_test.md](../results/isomer_rank/evidence_trees_test.md),
[evidence_trees_test_casmi2017.md](../results/isomer_rank/evidence_trees_test_casmi2017.md)). The rest of the design
stands: the prior set, evidence that any structure has, groups of the answer's source, de novo as one more source.
With these five features, how the evidence is combined is not what limits the ranking.

**Section 10's test, run on 13 November 2026: the organism prior fails its rule, narrowly, and stays off**
(`weights.ORGANISM` 0). CASMI 2022 transfer's never-seen molecules with no reference left and an annotated answer: 0.367
→ 0.387, +0.020 [−0.005, +0.046] (43 up, 39 down). Nothing reads lower with its interval below zero, and the closest
set to the hidden test gains: Enveda natural products +0.042 [+0.019, +0.066] (21 up, 1 down); CASMI 2017's annotated
answers with no reference left +0.039 [+0.010, +0.073]
([organism_prior_test.md](../results/isomer_rank/organism_prior_test.md)). Had it passed, the board forecast was
0.397, within the public board's noise of about 0.03.

**In short.** The ranking stage answers three questions, and only one of them should be learned. The score becomes a
prior that we set plus one evidence model that we train: small gradient-boosted trees (XGBoost) over evidence features
that any structure has, whatever its source. The trees are trained so that their output adds directly to the prior, with
no weight between the two. They replace the five evidence weights of the final score (a, b, f, l, an). The design
admits de novo candidates without retraining anything.

## 1. Why: three questions

1. **Which formula?** The precursor mass, the isotopes and the fragments answer it. The formula stage gives a posterior.
2. **Where does the answer come from?** An annotated database, PubChem only, or no database at all (de novo). This is a
   question about what the hidden test holds. No spectrum and no development set can teach it.
3. **Within a formula, which structure explains the spectrum?** This is chemistry: the DreaMS ranker, the fragment
   terms, the analogue terms and GLACIER's simulated spectra are evidence for it. It is the only part to learn.

Mixing them has gone wrong three times:

- **Weights fitted on development data learned that data's answer to question 2.** The tier-1 weights chosen mostly on
  GNPS timsTOF stress cost 0.020 on the board ([ranking_evidence.md](../results/isomer_rank/ranking_evidence.md)); the
  evidence weights differ between populations ([evidence_weights_probe.md](../results/isomer_rank/evidence_weights_probe.md)).
- **The archive's tree re-ranker learned "this is a library molecule"** from the literature counts, the database flag
  and the organism counts, and had to be retrained on regrouped data (legacy
  `docs/evaluation/rankers_review.md`, section 1.1).
- **De novo structures are buried by any model that learned "documented means right".** The archive's de novo round
  recovered 129 answers on its hard set by generation, and 15 of them got any score (legacy `results/rounds/dn15.md`).

## 2. The score

```
score(s) = prior(s) + E(s)
prior(s) = log(share of s's source / candidates of that source in the molecule) + λ × pop(s)     set by us
E(s)     = the evidence model's output                                                      learned
```

- `pop` is today's literature count, log1p(PubMed) + log1p(patents). The prior is today's class term with one share
  per source: annotated, PubChem-only, and later de novo. The shares and λ are set, not fitted, and the board judges
  them.
- **E is trained so that softmax(prior + E) over a molecule's candidates gives the answer the highest probability, with
  the prior held fixed** (XGBoost's base margin). So E comes out on the prior's scale by construction, and no weight
  joins them. The archive's trees used a ranking objective (`rank:ndcg`) whose output has no scale, and needed a tuned
  knob to mix them with the prior.
- Today's flat score is the special case where E is a weighted sum.

## 3. What the evidence model may see

| kind | rule | features |
|---|---|---|
| **evidence** about the candidate | depends on the spectrum and the structure together; E may only rise with it | the formula fit (`formula_llr`), the DreaMS cosine, the fragment term, the loss term, the analogue term; later GLACIER's cosine |
| **context** of the query | describes the measurement only, and varies inside every dataset | the number of peaks, the number of spectra, the precursor m/z, the ion mode, the closest analogue match, how well the best candidate's fragments explain the spectrum, the formula stage's confidence |

Left out on purpose:

- **literature counts, annotation flags, the source**: the prior's job;
- **features of the structure alone** (natural-product likeness, ring counts, size): they say "this kind of molecule
  tends to be the answer", a prior in disguise, and they would penalise de novo structures for looking unusual;
- **dataset or instrument labels**: they would let the trees learn one weight per dataset.

## 4. The shape of the evidence model

```
E(s) = g_formula(formula_llr, context) + g_cos(cos, context) + g_frag(frag, context) + g_loss(loss, context) + g_ana(ana, context)
```

- **One curve per evidence feature, and each curve may bend with the context.** XGBoost's interaction constraints
  enforce it: every tree uses one evidence feature and context features. Context is the same for all of a molecule's
  candidates, so it cannot rank them alone; it acts only through the curves.
- **Each curve rises with its evidence feature** (XGBoost's monotone constraints): a candidate never loses for
  explaining more peaks.
- This is the form the probe asked for: the analogue weight was 5.6 on GNPS timsTOF stress and 1.1 on Enveda natural
  products. If the reason is how close the analogues are, g_ana can be steep for close matches and flat for far ones.
- **Settings, fixed now:** depth 3, learning rate 0.05, a minimum leaf weight of 20 (a molecule's candidates weigh at
  most 1 together), at most 400 rounds with the number chosen by early stopping on held-out folds, no row subsampling
  (it would split molecules), no grid search.
- A few hundred small trees, trained in seconds, shipped as a JSON file beside `weights.py`.

## 5. Training data

- **Groups:** per molecule, its shortlist candidates (section 6) of the answer's source, across all formulas, with at
  least two candidates. Inside a group the source share is constant, so the trees cannot learn "annotated beats
  PubChem-only".
- **Only molecules the DreaMS ranker never saw**: it inflates its cosine on its own training molecules.
- **Cross-fitted** by the evaluation build's folds 0 to 4: five models for the out-of-fold readings, one on all folds
  to ship. The external-check fold (CASMI 2022 transfer, CASMI 2017) is never fitted on.

On the development folds (the shortlist of the shipped tier 1, library off):

| dataset | groups | median candidates per group | PubChem-only answers |
|---|---:|---:|---:|
| Enveda natural products | 166 | 29 | 0 |
| TIMS Bench plant standards | 17 | 32 | 0 |
| Public natural products | 794 | 44 | 0 |
| GNPS timsTOF stress | 1,898 | 43 | 890 |

About 980 natural-product groups: enough for small, constrained trees and nothing bigger. GNPS timsTOF stress doubles
the data only if the context explains why it differs; section 8 tests that.

## 6. The stages

1. **Spectra, formula, formula ranking, candidates**: unchanged. A de novo generator later adds candidates with the
   source `denovo` (the ranked contract's `source` column).
2. **Shortlist**: tier 1 with its weights frozen (a, λ, b of 12 November 2026) keeps each molecule's first 100. It only
   needs to keep the answer: it does for 166 of 166 never-seen Enveda natural products, 795 of 828 Public natural
   products and 1,904 of 2,124 GNPS timsTOF stress molecules whose answer is among the candidates. Its first candidate
   has the answer's formula for 99 to 100 % of the natural products (the formula stage alone: 64 to 88 %); in natural
   products the 100 are usually one formula (median 1).
3. **Evidence on the shortlist**: the fragment and analogue terms (computed from tier 1's score, as now; later GLACIER's
   cosine), and the context of each query.
4. **The evidence model**: E(s).
5. **The final order**: prior + E, the library rule first, the first 25 written.

## 7. What is fitted, and when

| part | fitted? | redone when |
|---|---|---|
| the formula stage's posterior | inside that stage | that stage changes |
| the shortlist's a, λ, b | frozen | never; its recall is checked instead |
| **the evidence model** | **yes, by folds** | an evidence feature is added or changed, or the DreaMS ranker changes |
| the source shares and λ of the final score | set | we decide; the board judges |

## 8. De novo

- **Generated structures enter with the source `denovo`** and get the same evidence features: the DreaMS cosine works
  on any SMILES, the fragment and analogue terms use RDKit, GLACIER takes any structure.
- **The generator's own confidence is not an evidence feature**: only de novo candidates would have it, so it would act
  as a source flag. It chooses which generated structures enter the shortlist, and spreads the de novo share among them
  (as `pop` spreads the annotated share).
- **The shortlist keeps places for each source**, for example the first 80 known candidates and the first 20 de novo
  ones, each by its own cheap score. Without a quota the prior keeps de novo candidates out.
- **The de novo share** starts as a set number. A later query-level stage may raise it when no known candidate explains
  the spectrum well, read from E's own output and trained by hiding the answer from known molecules' lists.
- **Checked before it is trusted**: generated structures inserted into the development molecules' lists, and the old
  answers that lose places counted (the archive's protocol).

## 9. The first test (pre-registered)

Does a tree model beat the weighted sum on the same evidence, and does the context make it carry over between
populations? Written on 13 November 2026, before the run.
Script: `pipeline/results/isomer_rank/scripts/evidence_trees_test.py`; record: `pipeline/results/isomer_rank/evidence_trees_test.{json,md}`.

**Rows.** The groups of section 5: development folds 0 to 4, molecules the ranker never saw whose answer is among the
first 100 of the shipped tier 1 with the library off (`build/isomer_rank/dev/evaluation/refit/shipped`), the candidates
of the answer's class (`score.annotated`) across all formulas, at least two. Two populations: **natural products**
(Enveda natural products, TIMS Bench plant standards, Public natural products) and **GNPS timsTOF stress**. Every
group weighs the same.

**Offset.** λ × pop with the shipped λ (0.0143). The class term is constant inside a group and left out.

**Evidence features**, as the stage computes them over the shipped tier 1's shortlist: `formula_llr`; the DreaMS
cosine as the stage fills it (`fit.EvaluationCandidates.cosine`); `frag` and `loss` (fragment_term, the tables of
`build/isomer_rank/dev/evaluation/fragments/shipped`); `ana` (analogue_term, the molecule's own reference spectra
hidden, `build/isomer_rank/dev/evaluation/analogues/shipped`).

**Context features**, per molecule, from the spectra the chain read and the same shortlist:

| feature | definition |
|---|---|
| peaks | the median number of peaks over the molecule's query spectra |
| spectra | the number of query spectra |
| precursor | the median precursor m/z |
| positive | the share of the query spectra with a positive adduct |
| best analogue | the highest entropy similarity among the molecule's analogues (analogue.py's search, its own reference spectra hidden); 0 without one |
| best fragment fit | the highest uncentred fragment score over the shortlist: the mean over spectra of Σ_p w_p log(0.2 + E[c, p]) (the probe's `frag`, `build/evidence_probe/features.parquet`) |
| formula confidence | the formula stage's posterior of its first formula (`formula_to_isomer/formulas.parquet`) |

**Three models**, each trained to maximise the mean log-probability of the answer within its group under
softmax(offset + E):

1. **linear**: E a weighted sum of the five evidence features (L2 1e-4; `fit.Candidates.maximise`);
2. **curves**: XGBoost, depth 1, the five evidence features, each monotone rising, no context;
3. **curves with context**: XGBoost, depth 3, the five evidence features monotone rising and the seven context
   features, each tree one evidence feature with any context features.

XGBoost settings for 2 and 3: learning rate 0.05, minimum leaf weight 20, no subsampling, L2 1 (the default), the
histogram method, the base margin the offset. **Rounds**: nested by folds. For each held-out fold, a 4-fold
cross-validation over the other four gives the round (at most 400) with the lowest mean held-out within-group log-loss;
the model is then trained on the four with that many rounds. A population's model on all folds takes its rounds from a
5-fold cross-validation.

**Readings.** The answer's mean reciprocal rank within its group, out of fold (ties count against it), and the share
placed first; per population and per dataset. The paired difference between models on the natural products, with a 95 %
interval from 2,000 bootstrap resamples of the molecules (seed 0). **Transfer**: each population's model on all its
folds read on the other population; the loss in a direction is the other population's out-of-fold reading with its own
model minus its reading with this one.

**The rule.** Model 3 goes into the stage when both hold:

- (a) on the natural products, model 3 minus model 1 is above zero with the interval above zero;
- (b) model 3's larger transfer loss is at most half of model 1's; if model 1's is below 0.01, model 3's must be at most
  0.01.

Otherwise the stage keeps the linear flat score, the simplest case of this design. Model 2 is read and not part of the
rule; it says whether the evidence features alone are mis-shaped. Also read, not part of the rule: model 3 trained on
both populations, read out of fold on the natural products (does GNPS timsTOF stress add anything as training data?).

Nothing here reads the external-check fold.

## 10. The organism prior (pre-registered, 13 November 2026)

Written and committed before the test runs.

**Why.** After section 9's test, a look at the development folds (not pre-registered, so a lead only): the answers of
Enveda natural products are reported from a median of 18 organisms and their same-class rivals from none (the index's
`n_taxa`); adding log(1 + organisms) to the shipped score raised their reciprocal rank within the group from 0.736 to
0.874. That is question 2's kind of term, which structures a test set holds, so it goes into the prior, and the board
judges it.

**The change.** Each source's share is spread over the molecule's candidates of that source in proportion to
(1 + organisms)^ω, not equally:

```
prior(s) = log(share of s's source) + ω log(1 + n_taxa(s)) − log Σ (1 + n_taxa(s'))^ω + λ × pop(s)
```

the sum over the molecule's candidates of s's source, every formula, as the class term counts them now. ω = 0 is the
current stage. **ω = 1, fixed by an argument and not fitted**: a structure reported from twice as many organisms is
twice as likely to be the answer. A source's total share does not change, so the organism prior moves no probability
between the annotated and the PubChem-only class; it reorders candidates within each. Everything else is as shipped: the
tier-1 weights of 12 November 2026, the flat tier 3's f, l and an, q = 1/3 and λ. The evidence weights are not
refitted: one change at a time.

**Built as** an option of the stage that is off when shipped: `score.class_term` takes a spread per candidate, the
stage reads `n_taxa` and the exponent (`weights.ORGANISM`, 0; a weights file's column `organism`).

**How it is read.** Tier 3 with the library off on the six evaluation datasets (`evaluation_refit.py`, variant
`organisms_ana`: the flat tier 3's per-molecule weights, `joint_ana`, with the exponent 1) against the flat tier 3
(`joint_ana`), paired by molecule, board-like MRR@25 with 95 % intervals: the development folds, then the external check
once (CASMI 2022 transfer and CASMI 2017). The strata are `evaluation_refit.py`'s plus one: never seen, no reference
spectrum left, reachable, **annotated answer**.

**The rule.** The organism prior is proposed for the stage and for a submission when CASMI 2022 transfer's never-seen
molecules with no reference left and an annotated answer (172) gain, with the interval above zero. The board forecast,
written before any submission: 0.386 + 0.57 × that gain, its range from the interval's ends (*14 November 2026:* the
factor holds within 0.01 for the six board moves that use no GLACIER simulation and not for the two that do;
[board_moves.md](../results/evaluation/board_moves/board_moves.md)). Read and reported, not part
of the rule: Enveda natural products, the closest set to the hidden test; the PubChem-only answers, which may lose
places to well-linked annotated rivals; every other dataset and stratum. A submission still needs the user's go-ahead.

## 11. Risks

- **Small data**: about 980 natural-product groups. The trees may gain nothing over the linear model; the test decides.
- **Context can leak the dataset**: a context feature that differs strongly between datasets lets the trees learn per
  dataset anyway. The transfer reading catches it.
- **The prior is still a guess.** On the development folds, none of the 977 never-seen natural-product molecules whose
  answer is in the shortlist has a PubChem-only answer; CASMI 2022 transfer's board-like stratum has 201 of 373. A lower
  PubChem-only share is the next experiment ([joint_evidence.md](../results/isomer_rank/joint_evidence.md), "What to
  test next").
- **Board noise**: the public board scores about 125 molecules; one molecule from rank 2 to rank 1 is worth 0.004.
- **Kaggle** needs XGBoost in the notebook's image, or the stage evaluates the trees' JSON itself.
