# The ranking stage, decoupled: a design and its rule (14 November 2026)

**Status: change A built on 14 November 2026, with deviations (section 6); the equal centring built and measured on its
own the same day, and adopted for sets fitted from then on; the cap on the ranker's pooled cosine built and measured
the same day, and not adopted (both in section 6); the rule for the first set with GLACIER's term and the fragment
terms together written and made runnable before any fit or reading of such a set (section 7a), not yet run; change B
not built.** The design was written and committed before any of it was built or fitted. On 14 November 2026 the tier numbers it used were replaced by the
names of the sets of weights ([the table](../isomer_rank/README.md#the-sets-of-weights)); the design's substance and
section 7's rule are unchanged. It follows
[ranking-evidence-model.md](ranking-evidence-model.md) (the evidence model's design and its two tests) and the merge of
main into the branch `ranking-evidence` (commit `179e49b`), and it replaces that design's "tiers". The nine-section
message that design grew from is in the appendix, verbatim, with what carries over.

**In short.** The pipeline's stages stay as they are: spectra cleaning, formula, formula ranking, the isomer lookup,
ranking. Only the ranking stage changes. Until change A it had "tiers", each built on top of the ranker's score, so
every added term was fitted on a base that held the others fixed, and two of them (GLACIER's term, and the fragment and
analogue terms) cannot run together. The ranking stage becomes four steps with one job each: a **shortlist** judged only
by recall; **scorers** that each read only the spectrum and the candidate's structure; a **prior** that we set; and one
**combiner**, the only place weights are fitted. Adding or removing a scorer means computing it and refitting the
combiner, in seconds; nothing else moves.

The work is two changes, one at a time:

- **Change A, the refactor:** the four steps, with the combiner's weights set to reproduce the best configuration the
  board has scored (the ranker with GLACIER's term, the set `ranker-glacier`, 0.392). No behaviour changes. The check
  was identical orders; on 14 November 2026 the user accepted a small tolerance in its place (section 6).
- **Change B, the combiner fit:** all scorer weights fitted together. It ships only by the rule in section 7.

## 1. Why: the ranking stage's coupling today

| set of weights | the ranking stage's score | board |
|---|---|---:|
| `formula-only` | the prior (class share, literature) + a × the formula fit | 0.188 (11 Nov) |
| `ranker-glacier` | the same + b × the DreaMS ranker's cosine, and + c × GLACIER's cosine on the first 100 candidates | 0.392 |
| `ranker-fragments` | the ranker's score (no GLACIER) + f × frag + l × loss on the first 100 | — |
| `ranker-fragments-analogues` | the ranker's score (no GLACIER) + f × frag + l × loss + an × ana on the first 100 | 0.386 |

- **c was fitted with the ranker's score held fixed;** so were f, l and an. Each is "what to add to a × formula + b ×
  cosine", and none was fitted beside the others.
- **The fragment and analogue terms read the ranker's score:** each is a ratio against the formula's likely isomers,
  and "likely" is weighted by the ranker's probabilities.
- **So the two additions exclude each other.** The stage refuses GLACIER's term in tiers 2 and 3, because their weights
  were fitted without it. (*14 November 2026, change A:* the stage no longer refuses the two together; no shipped set
  holds both, and the sets `ranker-fragments` and `ranker-fragments-analogues` hold no GLACIER weight.)

## 2. The ranking stage's four steps

| step | its one job | reads | judged by | fitted? |
|---|---|---|---|---|
| **shortlist** | keep about 100 candidates per molecule, cheaply | the prior, the formula fit, the DreaMS cosine | recall: is the answer among the 100 | no: the `ranker` set's weights (a 2.0887, λ 0.0143, b 24.8251), frozen |
| **scorers** | one number per shortlisted candidate | the query's spectra and the candidate's structure, nothing else | how well it separates the answer from its isomers | no (each scorer's own model is trained elsewhere, once) |
| **prior** | how likely each source's structures are in a test set | the candidate's source and literature counts | the public board | no: set by us |
| **combiner** | prior + one weighted sum of the scorers | the scorers' numbers and the prior | out-of-fold readings, the external check, the board | **yes: the only fitted part** |

The library rule and the output follow as now: candidates whose own reference spectra match the query at a mean cosine
of 0.7 or more first, then the combiner's order; the first 25 to the submission.

- **The shortlist's score is not passed on.** No scorer and no combiner weight depends on it. Its weights only decide
  which 100 candidates are scored, and it keeps the answer for 166 of 166 never-seen Enveda natural products, 795 of
  828 Public natural products and 1,904 of 2,124 GNPS timsTOF stress molecules whose answer is among the candidates.
  Candidates beyond the 100 follow in the shortlist's order.
- **No tiers.** The stage's `--tier` option goes. The shipped combiner names the scorers it uses, and the stage computes
  those; a development option names a subset. A stage without a spectrum model (the set `formula-only`) stays as the
  shortlist alone, for runs without torch.

## 3. The scorers

Each is a function of the query's spectra and the candidate's structure, computed for the shortlisted candidates:

| scorer | what it is | from |
|---|---|---|
| formula fit | the formula ranking stage's log-likelihood ratio of the candidate's formula (`formula_llr`) | the formula ranking stage |
| DreaMS cosine | the fine-tuned contrastive ranker (`sim67`): the adduct-weighted mean cosine of the query's and the candidate's embeddings | `contrastive.py` |
| GLACIER cosine | the mean over the query's comparable spectra of the matched-peak cosine with GLACIER's [M+H]+ simulation at 35 eV | `simulated.py` |
| fragments | `frag`: the peaks given the candidate's bond-cut fragments, against its formula's other shortlisted candidates | `fragment_term.py` |
| losses | `loss`: the observed diagnostic losses the candidate can make, against the same candidates | `fragment_term.py` |
| analogues | `ana`: how much the candidate resembles the library molecules whose spectra match the query under a mass shift, against the same candidates | `analogue_term.py` |

- **The fragment, loss and analogue scorers are centred with equal weights:** against the mean over the shortlisted
  candidates of the same formula, not a mean weighted by the ranker's probabilities. Within a formula this is a constant
  and changes no order; it removes the last place where a scorer read another step's score. (*Added 14 November 2026,
  when change A was built:*) **Between formulas it does change the order**, and the shortlist often holds more than one
  formula: Enveda natural products 84 of 171
  molecules, TIMS Bench plant standards 7 of 17, Public natural products 1,842 of 3,331, GNPS timsTOF stress 6,255 of
  8,020, CASMI 2022 transfer 284 of 467, CASMI 2017 90 of 163 (the molecules with a shortlist). So the change of
  centring is a change of behaviour, measured on its own (section 6).
- **A scorer reads no other scorer.** A molecule with no comparable spectrum for GLACIER gets 0 for every candidate,
  which changes nothing within it.
- **Rules carried over** from the earlier design: a scorer depends on the spectrum and the structure together, never on
  the structure alone (that would be a prior in disguise, and would penalise de novo structures); literature counts,
  annotation flags and the source are the prior's; no dataset or instrument labels.
- **De novo candidates** enter with the source `denovo` and get the same scorers. The generator's own confidence is not
  a scorer.

## 4. The prior (set, not fitted)

`prior(s) = log(share of s's source / the molecule's candidates of that source) + λ × pop(s)`, with the PubChem-only
share q = 1/3 (the user's decision of 10 November 2026), λ = 0.0143 (today's) and the organism exponent 0 (off). A de
novo source, when it comes, gets a share of its own. These change only by decision, and the board judges them.

## 5. The combiner

```
score(s) = prior(s) + Σ_k w_k × scorer_k(s)        k over the six scorers
```

- **Fitted** to maximise the mean log-probability of the answer within its group under a softmax of the score, with the
  prior held fixed. A group is a molecule's shortlisted candidates of the answer's source, across all formulas, with at
  least two candidates: inside a group the source share is a constant, so the combiner cannot learn "annotated beats
  PubChem-only". That is the prior's question.
- **Molecules:** the development folds 0 to 4; never seen by the DreaMS ranker (its cosine is inflated on its own
  training molecules) and not in MassSpecGym, which GLACIER was trained on (the evaluation build's
  `in_massspecgym_any_split`; GLACIER's cosine is inflated on those); the answer in the shortlist. That leaves about
  173 natural-product molecules (Enveda natural products 14, Public natural products 159; all 17 TIMS Bench plant
  standards are in MassSpecGym) and 1,295 GNPS timsTOF stress molecules (`pipeline/results/simulated_feature/fit.json`).
  (*Corrected 14 November 2026:* 16 of the 17 TIMS Bench plant standards are in MassSpecGym, so the natural products
  are 174: Enveda natural products 14, Public natural products 159 and 1 TIMS Bench plant standard.)
- **Partial pooling** between the two populations, natural products and GNPS timsTOF stress:
  - each population p has its own weights `w_k + δ_k,p`; the penalty `κ × Σ δ²` pulls them toward the shared `w`;
  - each scorer is divided by its standard deviation over the fitted rows first, so that the penalty treats them alike;
    the weights are reported back in the scorers' own units;
  - κ is chosen from 0.01, 0.1, 1, 10, 100 and 1,000 by the natural products' out-of-fold mean log-probability, by the
    evaluation build's folds (κ 0.01 is close to two separate fits, κ 1,000 close to one pooled fit);
  - **the shipped weights are the natural products' (`w + δ_NP`).**
- **Read beside it, not shipped:** the natural products alone (κ → 0) and everything pooled (κ → ∞).
- **Development readings are out of fold:** each development molecule is read with weights fitted without its fold.
- **Considered and not used:** letting molecules a model saw teach the other weights by leaving that model's scorer out
  of their groups. With correlated scorers (DreaMS and GLACIER both compare spectra) the other weights would grow to
  stand in for the missing one.

## 6. What is built

Change A, the refactor (no behaviour change), as planned:

1. The shortlist step: the ranker's score without GLACIER, frozen, first 100.
2. Scorers as separate functions over the shortlist: GLACIER's term becomes one; the fragment, loss and analogue
   scorers are centred with equal weights.
3. The combiner: `weights.COMBINER`, the weight of each scorer and their provenance; the stage computes the scorers it
   names. Change A ships a, b and c of the GLACIER notebook's pipeline, and 0 for the other three.
4. The stage's command line, `run.py`, `submission.py` and the Kaggle notebook without `--tier`; the readings scripts and
   the standard page in steps, not tiers.
5. Tests. **The check:** the refactored stage gives the same orders as the GLACIER notebook's pipeline on all six
   evaluation datasets.

**Change A as built (14 November 2026).** The stage runs the four steps: `shortlist.py` (each molecule's first 100 by
the `ranker` set's score, library off), `scorers.py` (one function per scorer, no weight: the formula fit, the ranker's
cosine, GLACIER's cosine, frag, loss, ana), the prior (`score.prior`) and `combiner.py` (the sets of weights, the
combined score and the order). `weights.COMBINER` holds the shipped sets of weights, each named by what it holds, and
`weights.DEFAULT` is `ranker-glacier`, the GLACIER notebook's pipeline (board 0.392): a, λ and b of the `ranker` set,
c = 17.767 on the first 100, and 0 for the fragment, loss and analogue terms. `--weights NAME` (or a dev weights file)
chooses the set in `stage.py`, `run.py`, `submission.py` and the notebook (`WEIGHTS`); `--tier` is gone everywhere
(the user's decision of 14 November 2026). The old tiers and their names now:
[the table](../isomer_rank/README.md#the-sets-of-weights). The check:
[refactor_check.md](../results/isomer_rank/refactor_check.md), the old and the new stage on the same inputs for all six
evaluation datasets and every set, within the tolerance the user accepted on 14 November 2026 (every score within
1e-4; two candidates swap places only when their old scores differ by less than 1e-4; the board-like MRR@25 of each
dataset and set within 0.001). All 136 runs were identical: the same scores and the same orders. The script's default
is three runs a dataset (`formula-only`, `ranker-glacier` and `ranker-fragments-analogues`, the twins hidden);
`--matrix full` runs every set under every library condition.

What differs from the plan above, and why:

- **Five named sets, not one.** The earlier scored pipelines stay reproducible as sets of weights: `formula-only`,
  `ranker`, `ranker-glacier` (the default), `ranker-fragments` and `ranker-fragments-analogues` (board 0.386). Each
  number is written once: the three sets after `ranker` extend it, hold only their own weights and constants, and
  name the weights of `ranker` they were fitted on; a set fitted on other ones is refused.
- **The shortlist's weights are the run's own a, λ and b**, not frozen apart from the combiner's: for every shipped
  set they are the `ranker` set's (section 2's plan), but a dev weights file shortlists by its own per-molecule a, λ and
  b, as the stage did before change A (`combiner.configure`, `shortlist_weights`). Change B, which fits a and b in the
  combiner, must freeze them to keep section 2's rule.
  `fit.write_weights_py` writes `weights.py` byte for byte from the fit's output (a test).
- **A scorer of weight 0 is not computed**, rather than computed and multiplied by 0: `ranker-glacier` computes no
  fragment or analogue term and needs no structure table (a test).
- **One tie rule for every set**: the score, then the formula's rank, then the candidates' order. The set with
  GLACIER's term used to break a tie of its score by the score without the term first; that rule is gone, and the check
  counts what it moved.
- **The centring is today's**, the shortlist's probabilities (`shortlist.centring_weights`), not the equal weights of
  section 3 (plan item 2). Between formulas the equal-weight centring changes the order (section 3), so it is a change
  of behaviour with its own measurement. The scorers take the centring weights as an explicit input (`centre`), so
  that change is one line.
- **An explicit "shortlisted candidates first" key** is an option (`shortlisted_first`; `score.order`'s
  `shortlisted`) that no shipped set uses, with unit tests. A row beyond the shortlist has no GLACIER, fragment or
  analogue value, so its score is the prior and the formula and spectral terms. Today it stays behind the shortlist
  with GLACIER's term only because c and the cosine are never negative; with the fragment terms a shortlisted
  candidate with negative evidence can fall below it. The option is for the later combiner, whose weights may be
  negative.
- **A molecule without a ranker cosine** keeps today's rule, now one named rule (`combiner.no_cosine_rule`, with a unit
  test): the `formula-only` set's a and λ and no spectral term, in the shortlist and the combiner alike, and every
  other scorer of the set (GLACIER's term included) over its shortlist by that score. No molecule of the six evaluation
  datasets takes this path.
- **No silent fallback.** A set whose inputs are missing (the ranker's checkpoint, torch, RDKit, GLACIER's checkpoint
  when no store or cache can hold its simulations) stops before it ranks, names what is missing, and names
  `--weights formula-only`, the set that needs none of them.
- **The record names the set** (`config.weights_set`) and its scorers (`config.configuration`) where it named a tier:
  contract `ranked/v4`, with `ranked/v3`'s columns; `read_ranked` reads every earlier contract. The readings' names
  follow (`formula_only_twins` for `t0_twins`, and so on); the dated snapshots keep theirs.

**The centring, measured on its own (14 November 2026).** What was built: the centring of frag, loss and ana is a named
property of each set of weights (`shortlist.CENTRINGS`): `probability`, as above, or `equal`, the plain mean over the
shortlisted candidates of the formula (section 3). The shipped sets `ranker-fragments` and `ranker-fragments-analogues`
name `probability`, the centring they were fitted and scored with, and their output did not move: the refactor check's
16 runs on the four small datasets were identical ([refactor_check_centring.md](../results/isomer_rank/refactor_check_centring.md)).
A set runs only with the centring its weights were fitted with: `fit.py --fit fragments --centring` records it (in the
fit's record, the per-molecule weights and `weights.py`), and the stage refuses a run that asks for another.
What the measurement decided ([equal_centring.md](../results/isomer_rank/equal_centring.md), by a criterion fixed
before any run): both parts hold, so **the equal centring is adopted for every set of weights fitted from now on**.
Out of fold, `ranker-fragments-analogues` with the equal centring against the probability centring reads +0.000
[+0.000, +0.000] on Enveda natural products (168 molecules) and −0.000 [−0.000, +0.000] on Public natural products
(844), and the one external read of CASMI 2022 transfer's key row −0.000 [−0.005, +0.003] (172 molecules). Two
findings explain the level reading. The fit of f, l and an cannot tell the two centrings apart: it works inside one
formula's shortlisted candidates, where a centring adds one constant per term, and gives the same weights under both.
And the equal centring moves the scores (0.66 on average per kept candidate of Enveda natural products) and reorders
the first 25 of 69 of its 171 molecules, but always below the answer's place (or with the answer outside the 100 kept),
so it moves no answer there: between formulas, and between a shortlisted candidate and one of the same formula beyond
the shortlist, whose terms are 0. It changes no first guess there, 5 of 3,331 in Public natural products and 110 of
8,020 in GNPS timsTOF stress. The shipped sets keep the probability
centring; a new set, such as change B's or section 7a's "refit", is fitted with the equal one.

**The cap on the ranker's pooled cosine, measured on its own (14 November 2026).** The ranker's cosine of a molecule is
the mean of its spectra's cosines weighted by adduct ([M+Na]+ a fifth of [M+H]+), divided by the weights' sum, so a
molecule with only weak-adduct spectra is restored to full strength. The cap divides by the larger of the sum and 1.
What was built: the pooling is a named property of the `ranker` set (`scorers.POOLINGS`: `weighted-mean`, as every
shipped set was fitted and scored, or `capped`), which every set that extends it names among what it was fitted on;
a dev run may ask for the cap with every weight held (`stage.py --pooling capped`, or a weights file's column), the
shortlist reading the same capped cosine; the record names the pooling. No cache is computed again: the caches hold
every (candidate, spectrum) cosine. The shipped sets did not move (20 runs identical:
[refactor_check_pooling.md](../results/isomer_rank/refactor_check_pooling.md)). What the measurement decided
([pooling_cap.md](../results/isomer_rank/pooling_cap.md), by a criterion fixed before any run): part (a) fails, so
**the pooling stays as scored**. `ranker-glacier` with the cap against it as shipped reads −0.001 [−0.003, +0.000] on
the 1,029 never-seen molecules of the three natural-product datasets together (the bar: above zero); Enveda natural
products +0.000 and Public natural products −0.001 [−0.003, +0.000] pass part (b). The cap touches 14 of Enveda's 168
molecules, 166 of Public natural products' 3,226, 155 of GNPS timsTOF stress's 8,012 and 9 of the public test file's
400. On the touched molecules it helps the `ranker` set (+0.015 [+0.001, +0.040] on Public natural products' 42
never-seen ones) and costs `ranker-glacier` (−0.020 [−0.066, +0.006] on the same 42). The external check was not read
for it.

Change B, the combiner fit:

6. `fit.py --combiner`: the groups of section 5, the partial-pooling fit, the per-molecule weights for the readings.
7. The readings of section 7, then the rule.
8. If the rule passes: `weights.COMBINER` from the fit, the standard page rebuilt, the board forecast written, and a
   submission proposed to the user.

## 7. The rule for change B (pre-registered)

**Compared:** the stage with the fitted combiner against the stage with change A's combiner (`ranker-glacier`, board
0.392), board-like MRR@25, paired by molecule, 95 % intervals from 2,000 bootstrap resamples (seed 0).
`ranker-fragments-analogues` (board 0.386) is read beside it. The development datasets out of fold; CASMI 2022 transfer
and CASMI 2017 read once.

**The key reading:** CASMI 2022 transfer's molecules the ranker never saw, with no reference spectrum left, reachable,
with an annotated answer (172 molecules; AGENTS.md's board reading).

**The fitted combiner ships when both hold:**

- (a) on the key reading, the difference's interval has its lower end above −0.02;
- (b) on Enveda natural products, out of fold, the difference's interval has its lower end above −0.02.

**A submission is proposed** when both hold and the key reading's difference is above zero. The forecast, written
before it: 0.392 + 0.57 × that difference, its range from the interval's ends.

*Note of 14 November 2026: the forecast factor is withdrawn.* Over all eight board moves between the nine scored
pipelines, the six that did not bring GLACIER's simulations in follow 0.57 of the key reading's gain within 0.01 (three
of them are the moves the factor was fitted on), but the two that brought them in (the first ranker trained with them,
and GLACIER's term) moved the board 0.069 and 0.025 more than that
([board_moves.md](../results/evaluation/board_moves/board_moves.md)). Change B refits GLACIER's weight, so the
factor cannot forecast it. The forecast is to be written again before change B is read.

**Otherwise** the refactored stage of change A stays, with the weights of `ranker-glacier`, and nothing else changes.

## 7a. The rule for the first set with GLACIER's term and the fragment terms together (pre-registered 14 November 2026)

*Written, and made runnable, on 14 November 2026, before any fit or reading of such a set: no set that holds GLACIER's
term together with the fragment, loss or analogue terms had then been fitted or read on any evaluation dataset; the
tests of the combined scoring use tiny synthetic data only. It is not section 7's rule: change B fits every weight in
one combiner, while this rule refits at most f, l and an, around GLACIER's term, and holds everything else. Where the
rule had to pin a choice its first text left open, the choice is the more conservative one, and it is marked
**pinned** in the list at the end.*

1. **What is tested.** The first set of weights that holds GLACIER's term and the fragment, loss and analogue terms
   together:

   ```
   score = prior + a × formula fit + b × ranker cosine + c × GLACIER cosine + f × frag + l × loss + an × ana
   ```

   the last four on each molecule's first 100 candidates by the ranker's score (the shortlist).

2. **Held, not fitted.** a, λ and b of the `ranker` set (2.0887, 0.0143, 24.8251), so the shortlist is the shipped
   one; the PubChem-only share 1/3; **c = 17.767**, the weight that scored 0.392 (the development datasets disagree
   about a better one: 18.68 on GNPS timsTOF stress, 6.93 on Public natural products; refitting it is change B's
   question); the tie rule; the rule for a molecule with no ranker cosine (`combiner.no_cosine_rule`); "shortlisted
   candidates first" stays off, as in both scored pipelines. The library rule and the 25 guesses are as now.
   **The pooled cosine** (added the same day, before any fit or reading): the pooled cosine of both candidates is the
   capped one if the cap's criterion keeps it and its external read does not stop it; otherwise it is the pooling as
   scored. With the cap, the candidates differ from `ranker-glacier` as scored by two changes. So step 6 reads
   `ranker-glacier` with the cap beside them, from the outputs of the cap's own measurement, and gives each change's
   part. The gates of point 6 stay as written: they compare the chosen candidate, with everything it holds, against
   `ranker-glacier` as scored. *As measured on 14 November 2026, the cap's criterion failed
   ([pooling_cap.md](../results/isomer_rank/pooling_cap.md)), so both candidates pool the ranker's cosine as scored
   (`weighted-mean`), "refit" is fitted on that pooling, and step 6 reads no `ranker-glacier` with the cap.*

3. **Two candidates, no third.**
   - **"reuse"**: f 2.3578, l 0.2871, an 3.1566 with the probability centring, exactly as scored in
     `ranker-fragments-analogues`. Nothing is fitted. It runs as the two shipped sets combined by name,
     `--weights ranker-glacier+ranker-fragments-analogues` (`combiner.combined`): a, λ and b from `ranker`, c and
     GLACIER's setting from `ranker-glacier`, f, l, an, their constants and the centring from
     `ranker-fragments-analogues`. No number is written anywhere.
   - **"refit"**: f, l and an fitted with c × GLACIER cosine inside the fixed offset
     (`fit.py --fit fragments --glacier-runs`). The centring is the one step 4's criterion keeps for new fits: **the
     equal centring** ([equal_centring.md](../results/isomer_rank/equal_centring.md); its external read did not stop
     it). The data: the natural-product development datasets (Enveda natural products, TIMS Bench plant standards,
     Public natural products), folds 0 to 4, molecules that neither the ranker nor GLACIER saw (`trained_on` false;
     the evaluation build's `in_massspecgym_any_split` false), the answer in the shortlist with at least one other
     candidate of its formula and class; the comparison sets, objective (the mean log-probability of the answer within
     its set), bounds (none), penalty (L2 1e-4) and optimiser (L-BFGS-B from zero) of `fit.py --fit fragments`. GNPS
     timsTOF stress is not fitted on. Each development molecule is read with f, l and an fitted without its fold; the
     external check with those fitted on every fold.

4. **The choice between them, on development data only.** The molecules: those of Enveda natural products, TIMS Bench
   plant standards and Public natural products, folds 0 to 4, that neither model saw (193, pooled). Board-like MRR@25
   (the library rule, the query's own twins hidden), "refit" read out of fold, paired by molecule, 95 % interval from
   2,000 bootstrap resamples (seed 0). **"refit" is chosen only if the interval of (refit − reuse) is above zero**
   (its lower end above 0). **Otherwise "reuse".** Reuse is the default because every one of its numbers has a board
   score behind it.

5. **Then the chosen candidate against `ranker-glacier`**: on the four development datasets (out of fold for
   "refit"), and on CASMI 2022 transfer and CASMI 2017, read once. `ranker-fragments-analogues` is read beside it.
   Board-like MRR@25, paired by molecule, 95 % intervals as in point 4: every molecule, the molecules the ranker never
   saw, and the key row (on the development datasets, the same row of folds 0 to 4).

6. **It is kept as a named set, and a submission is proposed to the user, when all hold:**
   - (a) on the key row (CASMI 2022 transfer: the ranker never saw the molecule, no reference spectrum left, the answer
     reachable and annotated; 172 molecules) the lower end of the interval of (chosen − `ranker-glacier`) is above
     −0.02;
   - (b) on Enveda natural products the lower end of the interval of the same difference is above −0.02;
   - (c) the key row's difference is above zero.

   **Otherwise `ranker-glacier` stays the default and nothing else changes.** No second candidate is read on the
   external check after the first; another variant needs a new rule.

7. **The forecast, written before the submission:** 0.392 + 0.57 × the key row's difference, its range from the
   interval's ends. Its weakness, stated beside it: 0.57 was fitted on three board moves, all of them changes of these
   same terms or weights; the two moves that brought GLACIER's simulations in beat the row's forecast by 0.069 and 0.025
   ([board_moves.md](../results/evaluation/board_moves/board_moves.md)).

8. **How the board result will be read:** a score within 0.03 of 0.392 is not evidence either way; 0.422 or more is a
   gain; 0.362 or less is a loss. **The user's decision, not decided here:** which two submissions are kept as finals.
   The proposal is to keep `ranker-glacier` (0.392) in every case.

9. **What step 6 will run, in order**, from this worktree's root (`combined_set.py` writes the choice, the readings,
   the verdict of point 6 and the forecast of point 7 into `pipeline/results/isomer_rank/combined_set.json` and `.md`;
   it refuses a second choice and a second external read):

   ```sh
   W=/home/dean/mass-spec-ranking-stage-decoupled; M=/home/dean/mass-spec; E=/home/dean/mass-spec-ranking-evidence
   T=$W/build/compare/new; PY="$M/.venv/bin/python -I"; cd $W
   DEV="enveda_natural_products timsbench_plant_standards public_natural_products gnps_timstof_stress"
   INPUTS="--tree $T --spectra-runs $M/build/evaluation_runs --reference $M/build/isomer_rank/reference \
     --cosines $E/build/evaluation_cosines/sim67 --structures $E/build/isomer_rank/analogue/structures.parquet \
     --simulations $M/build/glacier/simulations/MH_35eV $M/build/simulated_feature/simulations/MH_35eV $M/build/glacier/isomers/simulations/MH_35eV \
     --simulation-cache $W/build/compare/glacier_cache --glacier $M/build/glacier/glacier_msg.ckpt --numba-cache $W/build/compare/numba_new \
     --evaluation $M/build/evaluation --out $W/build/combined_set --fits $W/build/combined_set/fits/refit \
     --record pipeline/results/isomer_rank/combined_set.json"
   # 1. "refit": f, l and an around GLACIER's term, the equal centring, the pooling as scored (the only fit of the rule)
   $PY pipeline/isomer_rank/fit.py --fit fragments --glacier-runs $T --centring equal --no-weights-py --datasets $DEV \
     --runs $T --caches $E/build/evaluation_cosines/sim67 --evaluation $M/build/evaluation \
     --ranked $E/build/isomer_rank/dev/evaluation/refit/shipped \
     --fragments $W/build/centring/tables/equal/fragments --analogues $W/build/centring/tables/equal/analogues \
     --weights-out $W/build/combined_set/fits/refit --record pipeline/results/isomer_rank/fit_evidence_with_glacier.json
   # 2. the refit's weights on the external check (fitted on every fold); no answer is read
   $PY pipeline/results/isomer_rank/scripts/combined_set.py weights $INPUTS --fit-record pipeline/results/isomer_rank/fit_evidence_with_glacier.json
   # 3. both candidates on the four development datasets
   $PY pipeline/results/isomer_rank/scripts/combined_set.py run --candidate reuse $INPUTS
   $PY pipeline/results/isomer_rank/scripts/combined_set.py run --candidate refit $INPUTS
   # 4. point 4, once: the choice
   $PY pipeline/results/isomer_rank/scripts/combined_set.py choose $INPUTS
   # 5. point 5 on the development datasets, with point 6 (b)
   $PY pipeline/results/isomer_rank/scripts/combined_set.py report $INPUTS
   # 6. points 5 to 7, once: the chosen candidate on CASMI 2022 transfer and CASMI 2017, the verdict and the forecast
   $PY pipeline/results/isomer_rank/scripts/combined_set.py external $INPUTS
   ```

   *Note of 15 November 2026 on point 9 (the user's decision, below):* the six command lines stand, and commands 5 and
   6 now do more. Command 5 (`report`) reads both candidates against `ranker-glacier`, "refit" against "reuse", and
   point 6 (b) for each candidate. Command 6 (`external`) first makes the runs of both candidates on CASMI 2022 transfer
   and CASMI 2017 and checks every run to be read, then records that the read started, then reads both candidates once.
   It writes the three conditions and the forecast for each candidate, and the key row's difference between them. One
   command is added after command 5, and it reads no answer: `$PY pipeline/isomer_rank/fit.py --refit-set` writes the
   named set `ranker-glacier-fragments-analogues` from command 1's record. The interpreter also ran with `-B`, so that
   no `.pyc` file was written into another checkout.

**The molecules, counted on 14 November 2026 before the rule was used** (counting only: the evaluation build's
population, the runs of the `ranker` set with the library off and their term tables, and which molecules have a
comparable spectrum for GLACIER; no set with GLACIER's term and the fragment terms was run or read):

| dataset | folds 0 to 4 | the ranker never saw | neither model saw (point 4) | … the answer in the shortlist | … with a comparison set: the refit's fit (point 3) | … with a comparable spectrum for GLACIER |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 168 | 14 | 14 | 12 | 12 |
| TIMS Bench plant standards | 17 | 17 | 1 | 1 | 1 | 1 |
| Public natural products | 3,226 | 844 | 178 | 160 | 153 | 152 |
| **the three together** | 3,411 | 1,029 | **193** | 175 | **166** | 165 |
| GNPS timsTOF stress (neither fitted on nor in the choice) | 8,012 | 2,341 | 1,710 | 1,305 | 1,222 | 1,213 |

The design's section 5 expected about 174 natural-product molecules that neither model saw with the answer in the
shortlist; there are 175 (GLACIER's fit of c, which also required a comparable spectrum, read 174). The key row of
CASMI 2022 transfer holds 172 molecules (the count of step 4's one external read).

**Pinned or marked.**

- **Pinned (point 4): the molecules, pooled.** All 193 molecules of the three natural-product datasets, folds 0 to 4,
  that neither model saw, in one reading, each molecule once, whether or not its answer is in the shortlist (175 have
  it there). Public natural products are 178 of them, so the choice is mostly theirs.
- **Pinned (point 4): "above zero"** is the interval's lower end strictly above 0.
- **Pinned (point 3): the refit's molecules** are the 166 of point 3 as written, those whose answer is in the shortlist
  with at least one other candidate of its formula and class (a comparison set needs two). A molecule without a
  comparable spectrum for GLACIER is not left out: its GLACIER term is 0, as in the stage (1 of the 166). GLACIER's own
  fit of c left such molecules out; point 3 does not.
- **Marked (points 4 to 6): "reuse" is read in fold.** Its f, l and an were fitted on comparison sets that hold 166 of
  point 4's 193 molecules and 160 of Enveda natural products' 168; c was fitted on 174 of the 193. Its development
  readings favour it slightly: in point 4 that favours the default, and in point 6 (b) it favours proposing. The rule
  says "out of fold for 'refit'" and no more, so nothing is changed; the external check is not touched by it.
- **Pinned (point 6 b): Enveda natural products' molecules** are its 168 of folds 0 to 4 (the ranker saw none of them;
  GLACIER saw 154), as section 7's (b) reads; its 3 molecules of the external-check fold are not read. The difference
  is (chosen − `ranker-glacier`).
- **Marked (point 3): the two candidates differ in their centring too.** "reuse" keeps the probability centring it was
  scored with; "refit" is fitted with the equal centring, which step 4 adopted for new fits. The fit cannot tell the two
  centrings apart (step 4: the same weights under both), so "refit" differs from "reuse" by its f, l and an and by the
  centring, which step 4 measured at 0.001 or less on these datasets.
- **Marked (point 6 a): the key row** is AGENTS.md's (defined by the ranker alone): it holds molecules GLACIER saw. Both
  sides of the comparison hold GLACIER's term, so it is read as defined.
- **Marked (point 7): the factor 0.57.** Section 7's note withdrew it for change B, which refits c. This set holds c and
  changes the fragment terms, the kind of move the factor was fitted on; the forecast is written with its weakness, as
  point 7 says, and decides nothing.
- **Marked (point 9): the inputs** are this worktree's `build/` (the tree of the current code's readings, the equal
  term tables, GLACIER's cache) and the main checkout's and the ranking-evidence worktree's files, named by their real
  paths. The base runs of the refit's fit (the `ranker` set with the library off, the shipped fit's own) are the
  ranking-evidence worktree's; `fit.with_glacier` was checked, by counting, to find the same shortlist in them and in
  this tree's `ranker-glacier` runs on all four development datasets.

*Note of 15 November 2026: the user's decision.* The user decided that both candidates, "reuse" and "refit", are
submitted to Kaggle, and that the public board compares them. This changes what the rule decides. It does not change
what the rule reads or how. The pre-registered text above is kept as it was written. From this day it is read with
these seven points:

1. Points 1 to 3 stand. The two candidates are as defined there, and there is no third. The fit of "refit" is exactly
   command 1 of point 9.
2. Point 4's choice is still computed once and recorded as written. It no longer decides what is read on the external
   check or what is submitted.
3. Point 5: each candidate is read against `ranker-glacier` on the four development datasets ("refit" out of fold).
   Later each candidate is read once on CASMI 2022 transfer and CASMI 2017, both in one action.
   `ranker-fragments-analogues` is read beside them, and "refit" against "reuse".
4. Point 6: the three conditions are computed and recorded for each candidate. They no longer gate a submission.
   `ranker-glacier` stays the default set (`weights.DEFAULT`) whatever they say. What becomes the default after the
   board is the user's decision.
5. Point 7: a forecast is written for each candidate, whatever its conditions say: 0.392 + 0.57 × its key row's
   difference against `ranker-glacier`, the range from the interval's ends, with the weakness stated as in point 7. The
   key row's paired difference between the two candidates (refit − reuse) is recorded too, with its interval, and 0.57
   × that difference.
6. Point 8: a board score within 0.03 of 0.392 is not evidence either way. Added: a board difference under 0.03
   between the two candidates does not tell them apart.
7. After the external read nothing is refitted or changed, and no other variant is read on the external check.

To be submitted, "refit" is a named set in `pipeline/isomer_rank/weights.py`, because the Kaggle code dataset ships
only `.py` files: `ranker-glacier-fragments-analogues`. `fit.py --refit-set` writes it from command 1's committed
record (`pipeline/results/isomer_rank/fit_evidence_with_glacier.json`) and refuses a record that is not the rule's
refit. It extends `ranker`. It holds c = 17.767 and GLACIER's constants as `ranker-glacier` holds them; f, l and an as
fitted on every development fold (the numbers "refit" is read with on the external check); the constants of the
fragment, loss and analogue terms as `ranker-fragments-analogues` holds them; and the equal centring. It is not the
default. "reuse" needs no new set: the notebook runs the combined name `ranker-glacier+ranker-fragments-analogues`.

*Note of 15 November 2026: the outcome.* Both candidates were read once on the external check and then submitted
from commit `236c15f6` ([the submissions](../deploy/README.md#submissions)). All three conditions of point 6 held for
each. The record and the page hold every reading ([combined_set.md](../results/isomer_rank/combined_set.md)); the
script's action `board` wrote the public scores into them, read by point 8 as written before the submissions.

| candidate | key row against `ranker-glacier` (172 molecules) | forecast (range) | public score | against 0.392 |
|---|---|---|---:|---:|
| "reuse" | +0.061 [+0.034, +0.092] | 0.427 (0.411 to 0.444) | 0.408 | +0.016 |
| "refit" | +0.048 [+0.024, +0.076] | 0.420 (0.405 to 0.435) | 0.409 | +0.017 |

Both scores are within 0.03 of 0.392: by point 8 the board is not evidence either way. The board's difference between
the two is 0.001: it does not tell them apart. Both scores are under their forecasts, "reuse" 0.003 under its range:
the board moved 0.26 and 0.35 of the key row's gain, where the factor is 0.57. Nothing is refitted or changed after
these readings (the seventh point above). `ranker-glacier` stays the default; what becomes the default, and which two
submissions are kept as finals, is the user's decision.

## 8. Risks

- **GLACIER's term showed no gain on the natural products it never saw** (Public natural products that neither model
  saw: −0.003 [−0.021, +0.015]; `pipeline/results/simulated_feature/README.md`), yet it moved the board from 0.348 to
  0.392 and CASMI 2022 transfer's board stratum by +0.048. A fit that leans on those 173 molecules may give GLACIER a
  small weight and lose that gain. The partial pooling lets GNPS timsTOF stress hold it up as far as the natural
  products' out-of-fold fit allows, and the rule's comparison with `ranker-glacier` catches a loss.
- **Small data:** 173 natural-product molecules for six weights; the partial pooling exists for this.
- **Board noise:** the public board scores about 125 molecules; one molecule from rank 2 to rank 1 is worth 0.004.
- **Change A must reproduce the GLACIER notebook's pipeline exactly.** Any difference in order is a bug, not a result.
  (*14 November 2026:* the user accepted a tolerance for rounding and ties, section 6; a change of behaviour is still a
  bug.)

## Appendix: the nine-section design message of 13 November 2026, verbatim

The message below (13 November 2026, 19:45 UTC, this conversation) proposed small trees as the evidence model. What
became of each section:

| section | what carries over |
|---|---|
| 1. The score | **carries over:** a prior we set plus one learned part, trained with the prior held fixed so that no weight joins them. The learned part is a weighted sum, not trees. |
| 2. What the trees may see | **carries over** as the scorers' rules (section 3 above). The context features were tested and gave nothing. |
| 3. The shape of the trees | **dropped:** the trees failed their test ([evidence_trees_test.md](../results/isomer_rank/evidence_trees_test.md)). |
| 4. Training data | **carries over:** groups of the answer's source; molecules the models never saw. Now also those GLACIER never saw, with partial pooling. |
| 5. The stages | **replaced** by section 2 above. The shortlist no longer feeds its score to the scorers. |
| 6. What is fitted, and when | **carries over**, with the combiner in place of the trees. |
| 7. De novo | **carries over.** |
| 8. How to tell whether trees are worth it | **done:** the trees failed. Section 7 above is the new rule. |
| 9. Risks | **carries over** where it still applies (section 8 above). |

---

#### The concrete answer

Use small gradient-boosted trees in XGBoost (version 3.4.1 is already installed, and the archived pipeline used it too).

- **Training:** one softmax over each molecule's candidates, with the prior held fixed as an offset.
- **What they produce:** a log-likelihood that adds straight onto the prior, with no weight between the two.
- **What they replace:** the five fitted evidence weights in the final score (a, b, f, l, an).
- **What stays outside them:** the population part, meaning the class shares and the literature weight. We set those numbers; nothing fits them.

#### 1. The score

```
score(s) = prior(s) + E(s)
prior(s) = log(share of s's source / candidates of that source) + λ × literature(s)   ← set by us
E(s)     = the trees' output                                                       ← learned
```

- **The prior** is today's class term with one share per source: annotated, PubChem-only, and later de novo.
- **E(s)** says how much better candidate s explains the query than its rivals do.
- **Why no weight is needed between them:** the trees are trained to maximise the probability of the answer under softmax(prior + E), with the prior entered as XGBoost's fixed starting value. So E comes out on the prior's scale by construction.
- **The archived pipeline differs here.** It trained with a ranking objective (`rank:ndcg`), whose scores have no scale, so it needed a separate tuned weight to mix the trees with the prior.
- **Today's flat score is the simplest case** of this design: E as a weighted sum.

#### 2. What the trees may see

| kind | rule | features |
|---|---|---|
| **evidence about the candidate** | must depend on the spectrum and the structure together; the score may only rise with it | formula fit, DreaMS cosine, fragment term, loss term, analogue term; later GLACIER's cosine |
| **context of the query** | must describe the measurement only, and must vary inside every dataset | number of peaks, number of spectra, precursor m/z, ion mode, how close the best analogue match is, how much of the spectrum the best candidate's fragments explain, the formula stage's confidence |

Three kinds of feature are left out on purpose:

- **Literature counts, annotation flags and the source:** these are the prior's job.
- **Features of the structure alone**, such as natural-product likeness or ring counts: they say "this kind of molecule tends to be the answer". That is a prior in disguise, and it would penalise de novo structures for looking unusual.
- **Dataset or instrument labels:** they would let the trees learn one weight per dataset, which is the failure we are trying to remove.

#### 3. The shape of the trees

```
E(s) = g_cos(cos, context) + g_frag(frag, context) + g_loss(loss, context) + g_ana(ana, context) + g_formula(llr, context)
```

- **One curve per evidence feature, and each curve may bend with the context.** XGBoost's interaction constraints enforce this: every tree uses one evidence feature plus context features.
- **Context cannot rank candidates on its own.** It is the same for every candidate of a query, so it acts only through the curves.
- **Every curve rises with its evidence** (XGBoost's monotone constraints). A candidate can never lose for explaining more peaks.
- **This is what the probe asked for.** The analogue weight was 5.6 on GNPS timsTOF stress and 1.1 on Enveda natural products. If the cause is how close the analogues are, then g_ana can be steep for close matches and flat for distant ones. One weight cannot do that.
- **Settings fixed now, with no grid search:**
  - depth 3 and learning rate 0.05;
  - each leaf must hold at least the weight of about 20 molecules;
  - at most 400 rounds, with the number chosen by early stopping on held-out folds;
  - no row subsampling, because that would split molecules.
- **Size and cost:** a few hundred small trees, trained in seconds. They ship as a JSON file beside `weights.py`.

#### 4. Training data

- **Groups:** per molecule, its 100 shortlisted candidates that share the answer's source, across all formulas. Inside a group the source share is constant, so the trees cannot learn "annotated beats PubChem-only". That question belongs to the shares.
- **Only molecules the DreaMS ranker never saw**, because the ranker inflates its cosine on its own training molecules.
- **Folds:** the evaluation build's folds give five models for out-of-fold readings, plus one model trained on all folds to ship.

I counted the groups on the development folds just now:

| dataset | groups | median candidates per group | PubChem-only answers |
|---|---:|---:|---:|
| Enveda natural products | 166 | 29 | 0 |
| TIMS Bench plant standards | 17 | 32 | 0 |
| Public natural products | 794 | 44 | 0 |
| GNPS timsTOF stress | 1,898 | 43 | 890 |

- **About 980 natural-product groups.** That is small. It suits small, constrained trees and nothing bigger.
- **GNPS would double the data**, but only if the context explains why it differs. The first test in section 8 checks this.

#### 5. The stages

1. **Spectra → formula → formula ranking → candidates.** No change. A de novo generator later adds candidates with the source "de novo".
2. **Shortlist (today's tier 1, weights frozen):** each molecule's first 100 candidates. The shortlist only has to keep the answer.
   - It keeps it for all of Enveda's never-seen molecules, 96 % of Public natural products' and 90 % of GNPS timsTOF stress's.
   - The formula question is mostly settled here. Tier 1's first candidate already has the answer's formula for 99 to 100 % of the natural products, against 64 to 88 % for the formula stage alone. For natural products the 100 are usually all one formula.
3. **Evidence on the shortlist:** the fragment and analogue terms (later GLACIER's), plus the context of each query. All of this exists except the context.
4. **The trees** compute E(s).
5. **Final order:** prior plus E, with the library rule first, then the first 25 written out.

#### 6. What is fitted, and when

| part | fitted? | redone when |
|---|---|---|
| the formula stage's posterior | inside that stage | that stage changes |
| the shortlist's weights (a, λ, b) | frozen | never; we check the shortlist's recall instead |
| **the evidence trees** | **yes, fold by fold** | an evidence feature is added or changed, or the DreaMS ranker changes |
| the source shares and λ in the final score | set | we decide, and the board judges |

Before: five chained weights, each refitted on top of the others. After: one model, retrained in seconds, for one kind of change.

#### 7. De novo

- **Generated structures enter with the source "de novo"** and get the same evidence features. The DreaMS cosine works on any SMILES, fragments and analogues use RDKit, and GLACIER accepts any structure.
- **The generator's own confidence is not a tree feature.** Only de novo candidates would have it, so it would act as a source flag. Use it for two things only:
  - to choose which generated structures enter the shortlist;
  - to spread the de novo share among them, the way literature counts spread the annotated share.
- **Shortlist quota:** for example, the first 80 known candidates plus the first 20 de novo ones, each by its own cheap score. Without a quota the prior keeps them all out.
- **The de novo share** starts as a set number. A later small stage could raise it for a query when no known candidate explains the spectrum well. It would read that from E's own output, and it can be trained by hiding the answer from known molecules' lists.
- **Check before trusting it:** insert generated structures into the development lists and count the old answers that lose places. The archive used this check, and it found that most of the generated answers it recovered never scored.

#### 8. How to tell whether trees are worth it

Compare three models on the same groups and folds, with the settings fixed now:

1. **Linear:** one weight per evidence feature, which is today's flat score.
2. **Curves:** depth-1 trees, monotone, no context. This tests whether the evidence features have the wrong shape.
3. **Curves with context:** the model of section 3.

The reading is out-of-fold MRR within each group on the natural products, paired by molecule, with intervals. Then train on natural products and read on GNPS timsTOF stress, and the other way round.

The rule, fixed before the run: model 3 goes into the stage only if both of these hold.
- It beats the linear model on natural products, with the interval above zero.
- It halves the loss from using another population's model (0.064 now).

If it fails, we keep the linear flat score. That is this design's simplest case, so nothing is lost.

#### 9. Risks

- **Small data:** with about 980 groups, the trees may gain nothing over the linear model. The test decides.
- **Context can leak the dataset:** if peak counts or the precursor range differ strongly between datasets, the trees could learn one weight per dataset anyway. Training on one population and reading on the other catches this.
- **The prior is still a guess.** One fact from the development data supports a lower PubChem-only share: of the 977 never-seen natural-product molecules whose answer is in the shortlist, none has a PubChem-only answer.
- **Board noise:** the public board scores about 125 molecules, and one molecule moving from rank 2 to rank 1 is worth 0.004.
- **Kaggle:** XGBoost must be in the notebook's image. If it is not, the stage can read the trees' JSON and evaluate them itself, which is a short piece of code.

Shall I run the test in section 8? It changes nothing in the stage and needs only the cached features plus the context features.
