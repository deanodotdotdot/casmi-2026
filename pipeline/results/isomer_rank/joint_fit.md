# Every weight of the default set fitted together, on natural products (17 November 2026)

Written by hand from [`joint_fit.json`](joint_fit.json), the record of
[`scripts/joint_fit.py`](scripts/joint_fit.py). Branch `exp-joint-fit`.

**In short.** The default set `ranker-glacier-fragments-analogues` has weights fitted in layers on different molecules.
Fitted together on the natural-product development molecules, the weights move a long way: λ (the literature counts)
0.0143 → 0.277, b (the ranker's cosine) 24.8 → 10.1, c (GLACIER's cosine) 17.8 → 8.7, with f, l and an close to
where they were. Out of fold the fit gains +0.049 [+0.037, +0.061] board-like on 1,029 development molecules. On the
external check, read once, the key row (CASMI 2022 transfer, never seen, no reference spectrum left, annotated answer;
172 molecules) gains **+0.035 [+0.009, +0.064]**. The PubChem-only answers of the same stratum (201) lose **−0.060
[−0.090, −0.032]**, and the whole stratum (373) moves −0.016 [−0.038, +0.004]. The fit passes the shipping rule
written before the read, so it is written as the new set `ranker-glacier-fragments-analogues-joint`. It is **not**
the default. The forecast from the key row is 0.418 to 0.429, a move inside the board's noise of 0.03. The PubChem-only
loss is the risk: on the five board moves of 0.03 or more, those answers moved the same way as the board.

## The harness

`joint_fit.py build` puts every candidate row of the default set's runs (the six-dataset runs of the branch
`pubchem-only-share`) into one array per dataset:

- the formula fit, the literature counts and the class term at q = 1/3;
- the ranker's cosine, from the cosine cache, filled as the stage fills it;
- the shortlist, which is the `ranker` set's first 100, computed again here;
- on the shortlist, GLACIER's cosine and the fragment, loss and analogue terms (the equal centring). For the
  development datasets these come from the stored tables. For CASMI 2022 transfer and CASMI 2017 the stage's own
  scorers compute them.
- the accepted answers;
- formula-only's promoted keys under `twins` and `noref`, which `pipeline_readings.py` uses to assemble the board-like
  order.

A vector of weights is then read in under a second per dataset. **Check:** with the default set's weights, the harness
gives the default run's place for every molecule under all three library conditions. This holds for Enveda natural
products (171), TIMS Bench plant standards (17), Public natural products (3,332), CASMI 2022 transfer (467 with
candidates) and CASMI 2017 (164).

**The shortlist is held at the default's**, the `ranker` set's first 100. The design's section 2 has the shortlist
work this way. A vector's own a, λ and b would change the shortlist of almost every molecule: 167 of 171 in Enveda,
3,285 of 3,332 in Public natural products and 450 of 467 in CASMI 2022 transfer. For the chosen fit, the answer would
also enter the shortlist for 31 and leave it for 7 Public natural products molecules, and enter for 9 and leave for 25
CASMI 2022 transfer molecules. So the set says so: it shortlists by the `ranker` set (below).

## The fits

Each fit is cross-fitted over folds 0 to 4. The fit uses the development molecules that the ranker never saw, that are
reachable, and whose answer is in the shortlist with at least one other candidate. The class term at q = 1/3 is a fixed
offset, and the L2 penalty is 1e-4 (as in `fit.py`). The reading is board-like MRR@25, out of fold, paired by molecule
against the default set, with a 95 % bootstrap interval (2,000 resamples, seed 0).

| fit | a | λ | b | c | f | l | an | Enveda (168) | Enveda, no reference | TIMS Bench (17) | Public NP, never seen (844) | pooled (1,029) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| default | 2.089 | 0.0143 | 24.83 | 17.77 | 3.02 | −0.16 | 2.20 | 0.830 | 0.670 | 0.882 | 0.663 | 0.694 |
| (i) log-likelihood over the shortlist, all free | 2.42 | 0.278 | 10.29 | 8.62 | 2.42 | 0.05 | 1.94 | +0.052 [+0.027, +0.082] | +0.089 [+0.054, +0.125] | +0.088 [0.000, +0.176] | +0.047 [+0.034, +0.061] | +0.048 [+0.036, +0.060] |
| (ii) the same, a, λ, b held | held | held | held | 9.04 | 1.30 | 0.07 | 2.77 | −0.005 [−0.019, +0.007] | −0.010 [−0.028, +0.008] | 0.000 | +0.004 [−0.003, +0.011] | +0.003 [−0.003, +0.009] |
| **(iii) inside the answer's formula and class** (chosen) | held | **0.277** | **10.12** | **8.66** | **2.46** | **0.03** | **1.88** | **+0.052 [+0.028, +0.079]** | **+0.089 [+0.056, +0.124]** | **+0.088 [0.000, +0.206]** | **+0.048 [+0.035, +0.061]** | **+0.049 [+0.037, +0.061]** |
| (iv) (i) weighted to the documentation mix | 2.06 | 0.094 | 9.88 | 8.24 | 2.80 | 0.48 | 2.80 | +0.029 [+0.011, +0.051] | +0.064 [+0.040, +0.091] | +0.029 [0.000, +0.088] | +0.035 [+0.025, +0.045] | +0.034 [+0.024, +0.044] |
| (i) on the molecules GLACIER never saw (175) | 3.29 | 0.199 | 10.90 | 4.20 | 3.42 | 0.26 | 2.35 | +0.043 [+0.022, +0.069] | +0.084 [+0.052, +0.116] | +0.088 [0.000, +0.176] | +0.045 [+0.032, +0.059] | +0.046 [+0.034, +0.058] |
| (v) a direct search of MRR@25 (control) | 1.57 | 0.286 | 14.77 | 2.66 | 2.27 | 0.00 | 2.20 | +0.057 [+0.030, +0.089] | +0.093 [+0.057, +0.132] | +0.088 [0.000, +0.176] | +0.043 [+0.029, +0.056] | +0.046 [+0.033, +0.058] |

- **The spread between folds** is small for every log-likelihood fit. For (iii): λ 0.274 to 0.280, b 9.5 to 10.5, c 8.5
  to 8.9, f 2.3 to 2.9, l −0.20 to 0.16, an 1.76 to 1.94. The search (v) wanders: c 0.75 to 6.7, b 10.3 to 17.0.
- (i) fits 978 molecules and (iii) fits 955. In (iii), a is held because it is a constant inside one formula.
- **The rule chose (iii)**, the log-likelihood fit with the largest pooled gain. (v) does not beat it on every dataset.
- **Where the gain comes from (development only, after the rule's choice; `diagnose`).** The fit (iii) gains in
  proportion to the answer's PubMed records. Among the 1,029 development molecules, answers with no record (104) move
  −0.024 [−0.047, −0.002], 1 to 9 records (324) +0.030, 10 to 99 records (212) +0.059 and 100 or more (389) +0.079.
  Reweighted to CASMI 2022 transfer's mix of answers (58 % with no PubMed record, 26 % with 1 to 9, 7 % with 10 to
  99, 10 % with 100 or more), the gain is +0.006. Most of it is λ: λ alone gives −0.020 on the answers with no record
  and +0.059 on those with 100 or more. Every weight of (iii) but λ gains in each stratum (+0.007 to +0.020;
  reweighted +0.010). (iv) gains in each stratum, +0.015 [+0.004, +0.028] on the answers with no record; reweighted
  +0.020. The development datasets hold almost no PubChem-only answer (Enveda 1 of 171, Public NP none of 867), so no
  development reading can test the class prior against the spectra.
- **The temperature** (one scale on b, c, f, l and an for the 395 molecules with one spectrum or no [M+H]+ spectrum)
  fits 0.98 for (iii) and 0.92 for (iv). It moves the reading by at most +0.002. It is not worth a term.

## The rule, written before the external check (in `joint_fit.py` and the record)

The rule was committed in `8ff4ac98`, before the external check was read. It chooses the log-likelihood fit with the
largest pooled out-of-fold gain. The chosen fit is written as a set when two things hold: (a) on the key row, the
difference is above zero and the lower end of its interval is above −0.02; (b) on Enveda natural products, out of fold,
the lower end of the interval is above −0.02. **The amendment** was written after the diagnostics above and before any
external read. The rule's choice, (iii), is read first, and that reading counts. (iv) is read second and is reported as
a second reading.

## The external check

The two readings were made in this order. Each fit uses the weights fitted on every development fold. Board-like
MRR@25 against the default set, paired by molecule, with 95 % intervals. The one CASMI 2022 transfer molecule without
candidates counts 0 under both. The first run of (iii) left that molecule out (171 in the key row, +0.035 [+0.008,
+0.065]). The same weights were then read again with it counted; that is the only repeat.

| CASMI 2022 transfer | molecules | default | (iii), read first | (iv), read second |
|---|---:|---:|---|---|
| **never seen, no reference spectrum left, annotated answer** (the key row) | 172 | 0.378 | **+0.035 [+0.009, +0.064]** (51 up, 30 down) | +0.043 [+0.018, +0.069] (56 up, 22 down) |
| the same stratum, PubChem-only answers | 201 | 0.267 | **−0.060 [−0.090, −0.032]** (8 up, 69 down) | −0.062 [−0.088, −0.038] (10 up, 63 down) |
| the whole stratum | 373 | 0.318 | −0.016 [−0.038, +0.004] | −0.014 [−0.032, +0.006] |
| the whole dataset | 468 | 0.413 | −0.009 [−0.025, +0.009] | −0.006 [−0.022, +0.010] |
| CASMI 2017, the whole dataset | 164 | 0.708 | +0.029 [+0.001, +0.058] | +0.015 [−0.007, +0.037] |
| CASMI 2017, never seen, no reference left | 20 | 0.399 | +0.031 [−0.056, +0.138] | −0.009 [−0.105, +0.095] |

(iii) passes the rule: (a) +0.035, lower end +0.009; (b) Enveda +0.052, lower end +0.028.

**The forecast.** The public board has moved by 0.26 to 0.57 of the key row's gain. For (iii) that is 0.409 + 0.009 to
0.020 = **0.418 to 0.429**, inside the board's noise of 0.03. This reading should not be taken as more than that. The
fit moves the class prior against the spectra: a lower b and a higher λ give the class term and the literature counts
more weight. Annotated answers gain, and PubChem-only answers lose. The forecast record warns about exactly this split:
once, a gain on PubChem-only answers went with a board fall of 0.020; on the five board moves of 0.03 or more, those
answers moved the same way as the board. The whole stratum reads −0.016. The experiment of a lower PubChem-only class
share (`pubchem-only-share`) made the same kind of trade, with a smaller gain on the key row: +0.009 for −0.036.

## The set

`joint_fit.py record` writes [`joint_fit.json`](joint_fit.json). `joint_fit.py write-set` writes
`pipeline/isomer_rank/weight_sets/ranker-glacier-fragments-analogues-joint.json` from that record through
`fit.write_weights_py`, so no number is typed by hand. The default (`_stage.json`) does not change.

- **How a, λ and b are expressed.** The set extends `ranker`. It holds its own λ and b and takes a from `ranker`. It
  names `shortlist_by: "ranker"`. This is a new constant of a set, off unless a set names it (`combiner.shortlist_by`):
  the shortlist uses the `ranker` set's a, λ and b, and the combiner uses the set's own. Its `fitted_on` names the
  `ranker` set's weights, which define the shortlist the fit read, so the set is refused if they change. The only
  other change is one test's invariant ("a set that extends another names no weight of it"), which now exempts a set
  that names `shortlist_by`. A new test covers the option.
- **End to end.** `stage.py --weights ranker-glacier-fragments-analogues-joint` was run on Enveda natural products with
  the library off. It gives the harness's place for all 171 molecules, both library off and board-like (MRR@25 0.9075
  and 0.8845; these are the weights fitted on every fold, so they are not the out-of-fold reading).
- **Kaggle cost:** none. The scorers and the shortlist are the default's; only the weights differ. The set ships as
  one JSON file of about 2 KB in the code dataset.

## Reproduce

```
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py build --datasets enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer casmi2017
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py check --datasets enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer casmi2017
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py fit          # about 10 minutes, most of it the search (v)
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py diagnose
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py temperature --choice iii_within_formula_and_class
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py external     # the rule's choice; --choice iv_all_free_mix for the second reading
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py record
.venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py write-set
```

The build reads the default set's runs at `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share`
and the equal centring's term tables at `/home/dean/mass-spec-ranking-stage-decoupled/build/centring/tables/equal`
(`BASELINE` and `TABLES` in the script). It writes `build/joint_fit/`, about 1.4 GB.

# Follow-up (17 November 2026): a development population that can see PubChem-only answers

Asked by the manager after the morning's reading. **The base** is the set `ranker-glacier-fragments-analogues-npshare-before`
from branch `exp-structure-prior`, merged here. It holds the default's weights and the class-share form of
natural-product-likeness (NP), applied before the shortlist: np_annotated 0.5654, np_pubchem_only 2.47. Against the
shipped default, it reads +0.0001 on CASMI 2022 transfer's key row and +0.057 on its PubChem-only row.

**The population.** Every never-seen development molecule of folds 0 to 4 enters twice:

- as it is ("real" view), with weight 0.64;
- in the pseudo-PubChem-only view of `exp-structure-prior`, with weight 0.36. In that view the answer is re-classed
  PubChem-only (every source flag off, literature counts 0), and the shortlist is drawn again.

The molecules are Enveda natural products (168), TIMS Bench plant standards (17) and Public natural products (844):
1,029. The fit is the conditional log-likelihood of the answer among the molecule's shortlisted candidates, with the
class share q held at 1/3. It is cross-fitted by fold. It is made in two forms: (i) over the shortlist, and (iii) inside
the answer's formula and class.

**The steps.** Each step frees more weights:

- A: c, f, l, an;
- B: A and b;
- C: B and λ;
- D: C and a;
- E: D and the two NP weights, chosen from a 5-point grid by the training folds' likelihood;
- F: E, with the real view weighted to the documentation mix of fit (iv).

**The shortlist** is drawn by the `ranker` set's a, λ and b with the class-share prior before it, at the set's NP
weights. This is the base's shortlist in steps A to D.

**The harness's limit.** A candidate that enters a shortlist the default did not draw has no GLACIER, fragment or
analogue term, because it was not simulated. This is `exp-structure-prior`'s harness rule. Two checks were made before
any fit:

- The harness reproduces the base's place for 165 of Enveda natural products' 168 molecules against the base set run
  through the stage end to end: 0.8279 in the harness against 0.8274 in the stage.
- The pseudo view reads `exp-structure-prior`'s numbers: under the default, Enveda 0.7207 and Public NP 0.5001; the
  base gains +0.049 pooled on the pseudo view.

One Public NP development molecule has no NP-likeness values. It takes the mean, so no NP effect.

## The development reading (out of fold, board-like MRR@25, against the base)

The rule and the readings are in [`joint_fit_followup.json`](joint_fit_followup.json), committed before the external
reading.

| step | free weights | weights fitted on every fold | real view | pseudo view | objective (0.64 real + 0.36 pseudo) | objective, Enveda (168) | objective against the default |
|---|---|---|---|---|---|---|---|
| i/A | c f l an | c 10.42, f 1.63, l 0.19, an 3.36 | +0.003 [−0.003, +0.009] | −0.001 [−0.006, +0.004] | +0.0015 [−0.003, +0.006] | +0.003 | +0.018 |
| i/B | + b | b 12.28, c 11.15 | +0.010 [+0.003, +0.018] | **−0.006 [−0.011, −0.000]** | +0.005 | +0.009 | +0.021 |
| i/C | + λ | λ 0.150, b 12.07, c 10.74 | +0.040 [+0.030, +0.050] | **−0.018 [−0.025, −0.013]** | +0.019 | +0.019 | +0.035 |
| i/D | + a | a 1.99 | +0.039 | **−0.019** | +0.019 | +0.019 | +0.035 |
| i/E | + NP | NP 0.85 / 2.47 | +0.039 | **−0.020** | +0.018 | +0.018 | +0.034 |
| i/F | + mix | λ −0.009, b 11.65 | −0.002 | **−0.009 [−0.015, −0.004]** | −0.005 | −0.002 | +0.012 |
| **iii/A (chosen)** | c f l an | **c 10.12, f 1.45, l 0.23, an 3.67** | +0.004 [−0.003, +0.011] | +0.002 [−0.003, +0.007] | **+0.0032 [−0.002, +0.008]** | +0.004 [−0.007, +0.016] | +0.020 [+0.014, +0.026] |
| iii/B | + b | b 11.25, c 10.96 | +0.009 [+0.002, +0.017] | −0.005 [−0.011, +0.001] | +0.0042 [−0.002, +0.010] | +0.008 | +0.021 |
| iii/C | + λ | λ 0.266, b 10.51 | +0.048 [+0.037, +0.059] | **−0.024 [−0.030, −0.017]** | +0.022 | +0.021 | +0.039 |
| iii/D | + a | a 0.000 (a is a constant inside one formula) | +0.048 | **−0.024** | +0.022 | +0.020 | +0.038 |
| iii/E | + NP | NP 0.85 / 2.47 | +0.048 | **−0.028** | +0.021 | +0.021 | +0.037 |
| iii/F | + mix | λ 0.076, b 9.52, NP 0.5654 / 1.8 | +0.029 | **−0.020** | +0.011 | +0.011 | +0.028 |

- **Bold** pseudo-view entries lose against the base beyond their interval.
- The spread between folds is small: in iii/A, c ranges 9.96 to 10.28, f 1.18 to 1.93, l 0.06 to 0.40 and an 3.62 to
  3.76.
- By the answer's PubMed records, on the real view against the base, iii/A reads:

  | PubMed records | 0 | 1 to 9 | 10 to 99 | 100 or more |
  |---|---|---|---|---|
  | iii/A | +0.009 [−0.001, +0.025] | +0.005 | +0.005 | +0.001 |

  Steps C to E gain +0.06 to +0.07 on answers with 10 or more records and nothing on those with none: the morning's
  pattern.

**What it says.** Even with the pseudo view in the likelihood, freeing b or λ moves them as in the morning (b about 12,
λ 0.15 to 0.27). The pseudo view then loses: 0.006 for b, 0.018 to 0.028 with λ. The PubChem-only-like answers carry
only 0.36 of the likelihood, and the real view's gain on well-documented answers outweighs their loss. Refitting only
c, f, l and an on the base is level to slightly positive on both views.

**The rule** (committed in `b11d8dcd`, before any external reading) picks the candidate with the largest objective in
which neither view loses beyond its interval. Within 0.002 of that largest, it picks the one with fewer free weights,
then form (i). It picks none if no candidate beats the base by more than 0.003.

- The largest qualifying candidate was iii/B at +0.0042. Its pseudo-view interval reaches +0.001, so it does not lose
  beyond its interval.
- iii/A, at +0.0032 and with four free weights, is within 0.002 of it, so the rule chose **iii/A**.
- The choice was committed in `aef5c46e` before the read.

## The external check, read once with iii/A through the stage end to end

The set `ranker-glacier-fragments-analogues-npshare-joint` holds the base's block with iii/A's c, f, l and an. Its
shortlist is the base's, so it needed no new simulation. Board-like MRR@25, paired by molecule, 95 % intervals. hit@25
is given for the default, the base and the set. "Against the base" uses the base set's own stage runs (branch
`exp-structure-prior`).

| CASMI 2022 transfer | molecules | default → base → set | against the default | against the base (up, down) | hit@25 default / base / set |
|---|---:|---|---|---|---|
| **key row**: never seen, no reference left, annotated answer | 172 | 0.378 → 0.379 → 0.388 | +0.010 [−0.017, +0.036] | **+0.009 [−0.017, +0.036]** (32, 28) | 0.802 / 0.797 / 0.797 |
| PubChem-only answers, same stratum | 201 | 0.267 → 0.324 → 0.325 | +0.058 [+0.036, +0.082] | **+0.001 [−0.012, +0.016]** (28, 25) | 0.577 / 0.672 / 0.657 |
| the whole stratum | 373 | 0.318 → 0.349 → 0.354 | +0.036 [+0.019, +0.053] | +0.005 [−0.010, +0.019] | 0.681 / 0.729 / 0.721 |
| the whole dataset | 468 | 0.413 → 0.438 → 0.442 | +0.029 [+0.015, +0.044] | +0.005 [−0.007, +0.016] | 0.720 / 0.759 / 0.754 |
| CASMI 2017, the whole dataset | 164 | 0.708 → 0.715 → 0.714 | +0.006 [−0.011, +0.024] | −0.001 [−0.012, +0.010] | 0.933 / 0.939 / 0.933 |
| CASMI 2017, never seen, no reference left | 20 | 0.399 → 0.458 → 0.440 | +0.040 [−0.043, +0.136] | −0.018 [−0.076, +0.021] | 0.900 / 0.900 / 0.900 |

**The forecasts.**

- The repository's key-row rule, against the default: 0.411 to 0.414.
- **The manager's regression** (board ≈ 0.08 + 0.44 × key row + 0.63 × PubChem-only row, error about 0.02; not the
  repository's rule): +0.041 against the default, and **+0.005 against the base**. That difference against the base
  is well inside the regression's error.

**Step 7.** The set beats the base on the regression (+0.005), and neither row loses beyond its interval. So it is
written as a named set, with a test (`test_the_npshare_joint_set_is_the_base_with_the_follow_up_s_weights`). The
stage was run end to end on Enveda natural products with the set: the stage reads 0.8328 and the harness 0.8338, with
165 of 168 places equal (the base: 0.8274 against 0.8279). The 3 molecules that differ are explained by the harness's
limit above. On Enveda, with the weights fitted on every fold, the set reads +0.005 over the base. The gain over the
base is small everywhere: +0.003 on development, +0.005 on CASMI 2022 transfer. The set is the base with c, f, l and an
fitted again around the NP prior. It is not a change of the trade between annotated and PubChem-only answers.

**Kaggle cost** against the base: none. The scorers and the shortlist are the same, and the set is one JSON file. The
base itself costs NP-likeness of every candidate: about 260 s for 400 molecules (`exp-structure-prior`'s measurement).

Reproduce: `joint_fit.py keys --datasets ...`, `joint_fit.py followup [--check-only]`, `joint_fit.py external2`.

# Second follow-up (17 November 2026): the class term's margin set free

Asked by the manager. The question was whether the class margin, given a free coefficient, lets the fit lower the
spectral weights without costing the PubChem-only answers. The population, the base (`npshare-before`), its shortlist
and the harness are as in the follow-up. Only form (i), the fit over the shortlist, is used.

**The class term.** In the base, for candidate i of class k in its molecule:

```
cls_i = log(share_k) + w_k * np_i - LSE_k,    LSE_k = log(sum over the molecule's candidates j of class k of exp(w_k * np_j))
```

Here share_annotated = 2/3 and share_PubChem-only = 1/3. Without NP-likeness, LSE_k = log(n_k), the log of the class's
size. Up to a constant per molecule, cls_i = [PubChem-only] × log(q/(1−q)) + w_k·np_i − LSE_k.

The steps add free parameters to step i/B (b, c, f, l, an):

- **G:** κ multiplies the whole of cls_i, NP numerator included.
- **H:** [PubChem-only] × δ + w_k·np_i − κ_size × LSE_k. δ takes the place of log(q/(1−q)) = −0.693. The NP numerator
  keeps coefficient 1.
- **I:** H and λ.
- **J:** H and λ, a and the two NP weights.

The shortlist stays the base's: the class term at coefficient 1, before the shortlist. Check: with δ = −0.693 and
κ_size = 1, H gives the base's place for every molecule of every development dataset in both views.

## The development reading (out of fold, against the base, pooled over 1,029 molecules; [`joint_fit_margin.json`](joint_fit_margin.json))

| step @ pseudo weight | free weights (fitted on every fold) | real view | pseudo view | objective | Enveda real / pseudo |
|---|---|---|---|---|---|
| i/B @0.36 | b 12.3, c 11.2 | +0.010 [+0.003, +0.018] | −0.006 [−0.011, −0.000] | +0.005 | +0.020 / −0.011 |
| G @0.36 | κ **0.40** [0.38–0.41], b 10.6, c 10.5 | +0.002 [−0.007, +0.010] | +0.024 [+0.017, +0.030] | +0.010 | +0.004 / +0.013 |
| H @0.36 | δ **+0.09**, κ_size 0.82, b 11.4, c 11.3 | −0.014 [−0.023, −0.006] | +0.054 [+0.045, +0.064] | +0.010 | −0.009 / +0.031 |
| I @0.36 | λ 0.232, δ +0.99, κ_size 0.81, b 10.9, c 11.0 | +0.015 [+0.004, +0.026] | +0.059 [+0.049, +0.069] | +0.031 | +0.026 / +0.028 |
| **J @0.36 (chosen)** | a 1.64, λ 0.232, b 10.0, c 10.5, f 1.96, l 0.34, an 3.29, NP 0.5654 / 1.8, δ +0.385 [0.28–0.49], κ_size 0.535 [0.50–0.56] | **+0.019 [+0.008, +0.030]** | **+0.065 [+0.054, +0.077]** | +0.036 [+0.027, +0.044] | +0.031 / +0.035 |
| G @0.25 | κ 0.55 | +0.007 | +0.015 | +0.009 | |
| H @0.25 | δ −0.42, κ_size 0.85 | −0.002 | +0.032 | +0.010 | |
| I @0.25 | λ 0.243, δ +0.47 | +0.032 | +0.040 | +0.034 | |
| J @0.25 | δ −0.18, κ_size 0.55 | +0.029 | +0.041 | +0.034 | |
| G @0.5 | κ 0.26 | −0.007 | +0.038 | +0.010 | |
| H @0.5 | δ +0.68, κ_size 0.79 | −0.037 | +0.075 | +0.004 | |
| I @0.5 | δ +1.56 | −0.002 | +0.076 | +0.026 | |
| J @0.5 | δ +0.98, κ_size 0.51 | +0.002 | +0.083 | +0.031 | |

- **δ follows the assumed share of the pseudo view almost one for one.** For J it is −0.18 at 0.25, +0.39 at 0.36 and
  +0.98 at 0.5. κ for G is 0.55, 0.40 and 0.26 at the same three weights. The margin the fit finds is mostly the
  population's assumed class mix, not something the spectra say.
- **By PubMed records** (real view, J): answers with no record lose −0.069 [−0.103, −0.037] (104 molecules), 1 to 9
  records lose −0.020, 10 to 99 records gain +0.048 and 100 or more gain +0.059. λ again buys well-documented answers.
  I has the same pattern.
- **The rule** (committed in `cab31559` before any fit was read) needs a real-view gain of 0.01 or more with neither
  view losing beyond its interval, at 0.36. I and J qualify, and J has the larger objective (+0.036 against I's
  +0.031). The choice was committed in `0a882828` before the external reading.
- **The guard** (GNPS timsTOF stress) was **not read**. NP-likeness of its candidates exists only as a sample, and the
  stage run would not have fitted in the time.

## The external check, read once with J through the stage end to end

The set ran as `ranker-glacier-fragments-analogues-npshare-margin`. The stage runs the margin as a set's
`class_margin` (`structure_prior.margin_term`, the combiner only). It is off unless a set names it, and a unit test
covers it. The shortlist was drawn by the `ranker` set's a, λ, b with the class-share prior at NP 0.5654 / 1.8 before
it; GLACIER simulated 307 new structures (CASMI 2022 transfer) and 139 (CASMI 2017) into this checkout's cache.

| CASMI 2022 transfer | molecules | default → base → J | against the default (up, down) | against the base (up, down) | hit@25 default / base / J |
|---|---:|---|---|---|---|
| **key row**: never seen, no reference left, annotated answer | 172 | 0.378 → 0.379 → 0.296 | −0.082 [−0.122, −0.043] (24, 73) | **−0.082 [−0.120, −0.046]** (24, 72) | 0.802 / 0.797 / 0.727 |
| PubChem-only answers, same stratum | 201 | 0.267 → 0.324 → 0.415 | +0.148 [+0.112, +0.186] (99, 7) | **+0.091 [+0.063, +0.121]** (79, 10) | 0.577 / 0.672 / 0.726 |
| the whole stratum | 373 | 0.318 → 0.349 → 0.360 | +0.042 [+0.014, +0.072] | +0.011 [−0.014, +0.037] | 0.681 / 0.729 / 0.727 |
| the whole dataset | 468 | 0.413 → 0.438 → 0.444 | +0.031 [+0.007, +0.055] | +0.007 [−0.015, +0.028] | 0.720 / 0.759 / 0.759 |
| CASMI 2017, the whole dataset | 164 | 0.708 → 0.715 → 0.709 | +0.000 [−0.032, +0.031] | −0.007 [−0.034, +0.021] | 0.933 / 0.939 / 0.915 |

**The forecasts.**

- The repository's key-row rule, against the default: 0.362 to 0.388.
- **The manager's regression (not the repository's rule):** +0.057 against the default and +0.021 against the base.
- The two disagree in sign. The board has never scored a pipeline that trades annotated answers for PubChem-only ones
  at this scale.

**Not written as a set.** The key row loses beyond its interval, so the follow-up's condition (beat the base on both
rows, or on the regression, without losing on either row beyond its interval) fails. The set file was removed; the
reading is kept in [`joint_fit_margin_external.json`](joint_fit_margin_external.json).

The harness against the stage for J on CASMI 2022 transfer: 388 of 467 places are equal. Whole dataset 0.4422 against
0.4444; key row 0.2997 against 0.2961; PubChem-only row 0.4069 against 0.4152. The harness's development readings are
close in level.

**What it says.** Freeing the margin lets the fit lower b and c and still lift PubChem-only-like answers: the pseudo
view gains +0.065, and on CASMI 2022 transfer the PubChem-only row gains +0.091 over the base. But the fit buys that by
raising δ, the PubChem-only class's offset, which follows the assumed 0.36 share. With λ at 0.23, it also pays for it
with annotated answers that have few PubMed records. On CASMI 2022 transfer that is the key row, −0.082. The
development real view cannot show this, because its gain comes from answers with 10 or more PubMed records, and it
hides the loss on answers with none (−0.069), which are what the key row mostly holds. Reweighting the class term does
not escape the trade between the two rows; it moves along it. Which side the board rewards is the open question, and
only a submission can answer it.

Reproduce: `joint_fit.py margin`; `joint_fit.py external3` (writes the set and runs the stage; the set was then
removed by hand as above).

# Third follow-up (17 November 2026): the margin alone, λ and a held

Asked by the manager. The question: with λ and a held at the base's, does freeing the class margin still lose on
answers without a PubMed record? Under J they lost −0.069. The population, base, shortlist and harness are as in the
second follow-up; λ and a are held throughout. The steps:

- **K:** δ and κ_size free;
- **L:** K and c, f, l, an;
- **M:** L and b. M has the same free weights as H in the second follow-up and gives the same fit.

The rule (committed in `970e74c0` before any fit was read): a step qualifies only when, at pseudo weight 0.36, neither
view nor the real view's answers without a PubMed record lose beyond the interval. Record:
[`joint_fit_margin2.json`](joint_fit_margin2.json).

| step @ pseudo weight | free weights (fitted on every fold) | real view | pseudo view | objective | real, no PubMed record (104) | real, 100+ records |
|---|---|---|---|---|---|---|
| K @0.36 | δ +0.34 [0.20–0.56], κ_size 0.92 | **−0.020 [−0.025, −0.015]** | +0.041 [+0.034, +0.048] | +0.002 | −0.037 [−0.063, −0.017] | −0.022 |
| L @0.36 | δ +0.25, κ_size 0.87, c 10.4, f 1.37, l 0.26, an 3.70 | **−0.017 [−0.025, −0.010]** | +0.049 | +0.007 | −0.018 [−0.042, +0.005] | −0.021 |
| M @0.36 | δ +0.09, κ_size 0.82, b 11.4, c 11.3 | **−0.014 [−0.023, −0.006]** | +0.054 | +0.010 | −0.013 [−0.045, +0.019] | −0.018 |
| K @0.25 | δ −0.16, κ_size 0.96 | −0.011 | +0.022 | +0.001 | −0.023 | −0.012 |
| L @0.25 | δ −0.26, κ_size 0.91 | −0.006 [−0.013, +0.000] | +0.029 | +0.006 | −0.011 | −0.008 |
| M @0.25 | δ −0.42, κ_size 0.85 | −0.002 [−0.010, +0.006] | +0.032 | +0.010 | +0.005 | −0.003 |
| K @0.5 | δ +0.89 | −0.041 | +0.060 | −0.005 | −0.055 | −0.041 |
| L @0.5 | δ +0.83 | −0.037 | +0.067 | +0.000 | −0.046 | −0.042 |
| M @0.5 | δ +0.68 | −0.037 | +0.075 | +0.004 | −0.046 | −0.032 |

On Enveda natural products alone, at 0.36: K real −0.014 and pseudo +0.023; L −0.017 and +0.026; M −0.009 and +0.031.

**No step qualifies.** At 0.36 the real view loses beyond its interval in K, L and M, so **the external check was not
read**.

**What it says.** With λ held, the loss on answers without a PubMed record shrinks: −0.069 under J becomes −0.013 to
−0.037. But the real view now loses in every stratum (−0.01 to −0.02), because a larger PubChem-only margin lifts
PubChem-only rivals over annotated answers whatever their documentation. J's real-view gain came from λ, on
well-documented answers. The margin by itself is the same trade between the two classes as the class share q, and
its size follows the assumed share of the pseudo view (δ −0.16, +0.34 and +0.89 for K at 0.25, 0.36 and 0.5).
Reweighting on these development data does not find a vector that gains on annotated answers without costing
PubChem-only ones, or the reverse.

Reproduce: `joint_fit.py margin2`.
