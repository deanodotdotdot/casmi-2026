# The annotated class's share divided by the kind of annotation (17 November 2026)

Branch `exp-annotated-subclass`, made from `exp-structure-prior` (whose harness it uses). The question: inside the
annotated class, should a candidate that the index marks as a natural product (in COCONUT or in the taxonomy sources)
get a larger part of the class's share than a candidate annotated by other sources only? The default set,
`ranker-glacier-fragments-analogues`, divides the annotated class's two thirds of the prior equally among a molecule's
annotated candidates.

**The result.** The flag "in_coconut or in_taxonomy", at a weight capped at log 30 (a flagged candidate gets 30 times
the share of an annotated candidate without it), gains on CASMI 2022 transfer's key row **+0.0128 [+0.0046, +0.0231]
(19 up, 0 down)** and loses on its PubChem-only answers **-0.0044 [-0.0158, +0.0065] (13 up, 19 down)**. The forecast
for the public board is +0.003 to +0.007 (0.412 to 0.416), under the board's noise. The set
**`ranker-glacier-fragments-analogues-npflag`** holds it; the default set and its output are unchanged.

Written by [`scripts/annotated_subclass.py`](scripts/annotated_subclass.py) (record:
[annotated_subclass.json](annotated_subclass.json)); the stage's scorer is
[`pipeline/isomer_rank/annotation_kind.py`](../../isomer_rank/annotation_kind.py).

## How it was measured

- **The form** is the class-share form of [structure_prior.md](structure_prior.md)'s follow-up, inside the annotated
  class only. The annotated class keeps its two thirds and divides them in proportion to exp(sum of w_j x_j), where
  x_j are binary columns of the candidate's sources. The PubChem-only class keeps its third, divided equally. An
  annotated candidate's prior changes by f(c) - log(mean over the molecule's annotated candidates of exp(f)), and a
  PubChem-only candidate's by 0.
- **The columns**: `in_coconut`; `in_taxonomy`; "natural-product flagged" (`in_coconut` or `in_taxonomy`); "other
  flags only" (annotated, neither flag); and as controls the counts log1p(n_taxa) and log1p(PubMed records). In the
  index, `in_taxonomy` is set exactly when n_taxa > 0, on every candidate read, so "n_taxa > 0" is `in_taxonomy` and
  is not run apart. Each set of columns was read with and without natural-product-likeness (the other branch's
  w_annotated · NP) as a second factor.
- **The harness** re-ranks the default's kept 100 per molecule (exp-structure-prior's tables of the library-off runs
  of branch `pubchem-only-share`). It reproduces the default's board-like places exactly on every molecule read (0
  differ). Board-like: the twins hidden, MRR@25, an unreachable answer counts 0, 95 % bootstrap intervals over
  molecules (2,000 resamples).
- **The fit**: the conditional log-likelihood of the answer among its molecule's annotated kept candidates (the class
  term cancels inside the class), the default's score as a fixed offset, L2 1e-4. The molecules: folds 0 to 4 that the
  ranker never saw, Enveda natural products (168), TIMS Bench plant standards (17) and Public natural products (844):
  1,029. Each held-out fold is read with weights fitted on the other four. Three weightings: **flat**; **pm0**, the
  answers without a PubMed record only (104 molecules); **mix**, weighted to CASMI 2022 transfer's documentation mix
  (58 % none, 26 % 1 to 9, 7 % 10 to 99, 10 % 100 or more). The binary weights are bounded by a cap: log 3, log 10, log
  30, or 15 ("none").
- **A composition fact that limits all of this**: every development answer inside the kept 100 is natural-product
  flagged (984 of 984; in_coconut 99.4 % to 100 %). Their annotated kept competitors are flagged 75 % to 84 %. So the
  development folds cannot show what the flag costs an annotated answer that lacks it. The flag's weight is not
  identified there: uncapped it runs to 5.4 to 6.4, held only by the L2 penalty.

## The development reading (folds 0 to 4, cross-fitted, after the shortlist)

Board-like MRR@25, the variant minus the default, paired by molecule; by the answer's PubMed records (pooled). No cap
("none": the bound 15, never reached).

| columns | fit | weights (every fold) | spread over the held-out folds | pooled (1,029) | 0 records (104) | 1-9 (324) | 10-99 (212) | 100+ (389) | weighted to CASMI 2022's mix |
|---|---|---|---|---|---|---|---|---|---:|
| in_coconut | flat | +5.41 | +4.74 to +6.36 | +0.0073 [+0.0030, +0.0119] (56 up, 1 down) | +0.0016 | +0.0112 | +0.0108 | +0.0038 | +0.0049 |
| in_coconut | pm0 | +2.31 | +2.04 to +2.44 | +0.0060 [+0.0025, +0.0100] (48 up, 1 down) | +0.0011 | +0.0095 | +0.0084 | +0.0030 | +0.0040 |
| in_coconut | mix | +5.37 | +4.69 to +5.82 | +0.0073 [+0.0029, +0.0122] (56 up, 1 down) | +0.0016 | +0.0112 | +0.0108 | +0.0038 | +0.0049 |
| in_taxonomy | flat | +1.47 | +1.40 to +1.54 | +0.0053 [-0.0012, +0.0114] (101 up, 42 down) | -0.0144 | -0.0050 | +0.0170 | +0.0127 | -0.0072 |
| in_taxonomy | pm0 | -0.92 | -1.12 to -0.74 | -0.0183 [-0.0241, -0.0128] (26 up, 135 down) | -0.0057 | -0.0138 | -0.0167 | -0.0263 | -0.0105 |
| in_taxonomy | mix | -0.06 | -0.24 to +0.03 | -0.0005 [-0.0019, +0.0005] (7 up, 18 down) | +0.0000 | +0.0011 | -0.0013 | -0.0016 | +0.0000 |
| in_coconut or in_taxonomy | flat | +6.14 | +5.43 to +6.37 | +0.0075 [+0.0042, +0.0115] (53 up, 0 down) | +0.0018 | +0.0110 | +0.0076 | +0.0062 | +0.0049 |
| in_coconut or in_taxonomy | pm0 | +2.30 | +2.03 to +2.43 | +0.0059 [+0.0031, +0.0091] (46 up, 0 down) | +0.0011 | +0.0093 | +0.0052 | +0.0047 | +0.0038 |
| in_coconut or in_taxonomy | mix | +5.57 | +4.89 to +5.81 | +0.0075 [+0.0041, +0.0115] (53 up, 0 down) | +0.0018 | +0.0110 | +0.0076 | +0.0062 | +0.0049 |
| in_coconut, in_taxonomy | flat | +4.97, +1.14 | +4.18 to +6.00; +1.05 to +1.22 | +0.0097 [+0.0028, +0.0166] (107 up, 37 down) | -0.0123 | +0.0030 | +0.0241 | +0.0134 | -0.0034 |
| in_coconut, in_taxonomy | pm0 | +2.72, -1.15 | +2.49 to +2.84; -1.35 to -0.98 | -0.0127 [-0.0192, -0.0065] (43 up, 122 down) | -0.0032 | -0.0041 | -0.0103 | -0.0236 | -0.0059 |
| in_coconut, in_taxonomy | mix | +5.48, -0.31 | +4.80 to +5.97; -0.50 to -0.24 | +0.0041 [-0.0012, +0.0094] (57 up, 43 down) | +0.0026 | +0.0098 | +0.0051 | -0.0009 | +0.0043 |
| in_coconut, in_taxonomy, other flags only | flat | +3.34, +1.13, -3.28 | +2.20 to +4.53; +1.04 to +1.20; -3.45 to -2.63 | +0.0097 [+0.0027, +0.0169] (107 up, 37 down) | -0.0122 | +0.0028 | +0.0241 | +0.0135 | -0.0034 |
| in_coconut, in_taxonomy, other flags only | mix | +3.45, -0.32, -3.26 | +2.48 to +3.99; -0.50 to -0.24; -3.41 to -3.08 | +0.0041 [-0.0005, +0.0091] (56 up, 44 down) | +0.0026 | +0.0098 | +0.0051 | -0.0006 | +0.0043 |
| control: log1p(n_taxa) | flat | +0.69 | +0.66 to +0.70 | +0.0210 [+0.0129, +0.0300] (131 up, 57 down) | -0.0249 | +0.0043 | +0.0388 | +0.0374 | -0.0071 |
| control: log1p(n_taxa) | pm0 | -0.73 | -0.92 to -0.51 | -0.0515 [-0.0616, -0.0418] (29 up, 212 down) | +0.0016 | -0.0256 | -0.0616 | -0.0818 | -0.0177 |
| control: log1p(n_taxa) | mix | +0.17 | +0.13 to +0.20 | +0.0078 [+0.0036, +0.0121] (84 up, 21 down) | -0.0052 | +0.0061 | +0.0107 | +0.0111 | +0.0003 |
| control: log1p(PubMed records) | flat | +0.69 | +0.66 to +0.72 | +0.0436 [+0.0329, +0.0544] (163 up, 39 down) | -0.0127 | +0.0323 | +0.0511 | +0.0639 | +0.0106 |
| control: log1p(PubMed records) | pm0 | -3.10 | -3.86 to -2.70 | -0.1578 [-0.1765, -0.1388] (19 up, 343 down) | +0.0104 | -0.1549 | -0.2006 | -0.1819 | -0.0649 |
| control: log1p(PubMed records) | mix | +0.17 | +0.13 to +0.21 | +0.0186 [+0.0129, +0.0248] (108 up, 14 down) | -0.0021 | +0.0085 | +0.0238 | +0.0297 | +0.0055 |

The full grid (every cap, (in_coconut or in_taxonomy) with in_taxonomy, the "other flags only" column with pm0) is in
the record.

What the development folds say:

- **The natural-product flag helps every stratum and hurts no molecule.** "in_coconut or in_taxonomy" reads +0.0075
  pooled, 53 up and 0 down, and gains in each PubMed stratum, +0.0018 on the answers without a PubMed record. in_coconut
  alone reads nearly the same.
- **in_taxonomy is a documentation column, like the counts.** Fitted flat it gains on the well-documented answers and
  loses on those without a PubMed record (-0.014); fitted on those answers its weight turns negative. The two-column
  fits with in_taxonomy follow it: flat they lose on the undocumented answers, pm0 they lose everywhere.
- **The controls fail as pitfall 1 said.** log1p(n_taxa) and log1p(PubMed records) gain most pooled (+0.021, +0.044)
  and lose on the answers without a PubMed record (-0.025, -0.013); fitted on those answers alone, they lose
  everything else.
- **The weighting barely matters for the flag.** pm0 fits a smaller weight (2.30) and reads a little less; the mix fit
  gives the flat reading.

**The caps** (the flag "in_coconut or in_taxonomy"; the cap binds on every fold for flat and mix):

| cap (times the share of an annotated candidate without the flag) | weight | pooled | 0 records | 1-9 | 10-99 | 100+ |
|---|---:|---|---|---|---|---|
| 3 | +1.10 | +0.0039 [+0.0017, +0.0065] (34 up, 0 down) | +0.0010 [+0.0002, +0.0023] (6 up, 0 down) | +0.0061 | +0.0031 | +0.0033 |
| 10 | +2.30 | +0.0059 [+0.0032, +0.0091] (47 up, 0 down) | +0.0013 [+0.0002, +0.0029] (6 up, 0 down) | +0.0094 | +0.0052 | +0.0047 |
| 30 | +3.40 | +0.0075 [+0.0041, +0.0112] (52 up, 0 down) | +0.0016 [+0.0004, +0.0032] (7 up, 0 down) | +0.0110 | +0.0076 | +0.0061 |
| none (flat fit) | +6.14 | +0.0075 [+0.0042, +0.0115] (53 up, 0 down) | +0.0018 [+0.0005, +0.0033] (7 up, 0 down) | +0.0110 | +0.0076 | +0.0062 |

Lifting the cap from 30 to none gains one molecule (+0.0001 pooled, +0.0002 on the answers without a PubMed record);
the cap 3 costs about half the gain. What a cap saves cannot be read here: no development answer lacks the flag.

**Natural-product-likeness as a second factor** (the other branch's w_annotated · NP inside the class) is worse on the
answers without a PubMed record: with the flag, flat, +0.0086 pooled (83 up, 40 down) but -0.0012 on those answers
(against +0.0018 without it); mix -0.0002; pm0 fits its weight to 0.06. **Without it is better.**

**Before the shortlist** (the shortlist drawn with the division in the ranker's score; read on Enveda natural products
and Public natural products, 1,011 molecules, from the capture of every candidate's scorer values; a candidate that
newly enters a shortlist has no GLACIER, fragment or analogue term, so this is an approximation, not the stage's run):

| cap | after the shortlist | before the shortlist | answers inside the shortlist | candidates that newly enter |
|---|---|---|---|---:|
| 3 | +0.0040 (0 records +0.0010) | +0.0040 (+0.0010) | 0.951 → 0.955 | 1,610 |
| 10 | +0.0061 (+0.0013) | +0.0061 (+0.0013) | 0.951 → 0.956 | 3,194 |
| 30 | +0.0071 (+0.0016) | +0.0071 (+0.0016) | 0.951 → 0.956 | 4,476 |
| none | +0.0072 (+0.0018) | +0.0072 (+0.0018) | 0.951 → 0.956 | 6,253 |

Drawing the shortlist with the division brings 0.5 % more answers inside it, but in this approximation none of them
reaches the first 25. It gains nothing, so the form stays after the shortlist (no new simulations for GLACIER).

## The choice (written and committed before the guard and the external check)

Rule: among the variants after the shortlist whose pooled development reading does not lose, the best reading on the
answers without a PubMed record; readings within 0.001 of the best are tied; among the tied, the fewest weights, then
the largest pooled reading, then the lowest cap whose pooled reading is within 0.001 of that largest (a hedge for
annotated answers without the flags, which the development folds do not hold). Before the shortlist only if it reads
better on those answers by more than 0.001.

The best on the answers without a PubMed record is +0.0026 (two columns, in_coconut and in_taxonomy, mix fit; 57 up,
43 down pooled). Tied within 0.001 with one weight: in_coconut or in_taxonomy (none: +0.0018; cap 30: +0.0016) and
in_coconut (+0.0016). Largest pooled: the flag, +0.0075; the lowest cap within 0.001 of it: 30. **Chosen: "in_coconut
or in_taxonomy", weight log 30 = 3.40, after the shortlist.** Committed in `418b4404`.

## The guard (GNPS timsTOF stress, never seen, folds 0 to 4; read, not fitted)

| form | annotated answers (1,841) | PubChem-only answers (500) |
|---|---|---|
| class-share form (the choice) | +0.0034 [+0.0019, +0.0052] (43 up, 0 down) | **-0.0092 [-0.0168, -0.0027] (12 up, 17 down)** |
| demotion form (information) | +0.0029 [+0.0015, +0.0048] (36 up, 0 down) | -0.0089 [-0.0171, -0.0019] (15 up, 17 down) |

**The warning.** The guard's PubChem-only answers lose. The rule written then (commit `9e863bd5`, before the external
check): read the *demotion form*, which lowers each annotated candidate without the flag by w and raises no candidate.
It replaces the class-share form if it does not lose on the guard's PubChem-only answers and reads as well on
development. It loses there too (-0.0089), so the class-share form stays the choice.

**Why both lose.** "PubChem-only" is the evaluation build's class of the answer. The stage's index annotates 246 of
those 500 answers. 152 of them are annotated by other flags only, and they lose -0.032 (0 up, 12 down). The stage's
own PubChem-only answers (203) read -0.0001 (9 up, 5 down); its flagged ones (94) gain +0.0039. The cost falls on
annotated answers without the natural-product flag (synthetic products of the stress set), the case the development
folds do not hold.

**The task's premise does not hold.** Keeping the classes' shares does not keep a PubChem-only answer's place: a
flagged annotated competitor rises inside its class and so also rises against the PubChem-only candidates.

## The external check (read once, with the choice)

CASMI 2022 transfer and CASMI 2017, board-like MRR@25, the default set against the set (the harness's reading; it
equals the stage's, below).

| dataset | row | molecules | default | the set | paired difference [95 %] |
|---|---|---:|---:|---:|---|
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4180 | +0.0048 [-0.0017, +0.0118] (38 up, 20 down) |
| CASMI 2022 transfer | never seen, no reference left (stratum) | 373 | 0.3184 | 0.3220 | +0.0035 [-0.0041, +0.0109] (32 up, 19 down) |
| CASMI 2022 transfer | **key row: stratum, annotated answer** | 172 | 0.3784 | 0.3912 | **+0.0128 [+0.0046, +0.0231] (19 up, 0 down)** |
| CASMI 2022 transfer | **stratum, PubChem-only answer** | 201 | 0.2671 | 0.2627 | **-0.0044 [-0.0158, +0.0065] (13 up, 19 down)** |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7151 | +0.0069 [+0.0008, +0.0163] (9 up, 1 down) |
| CASMI 2017 | never seen, no reference left (stratum) | 20 | 0.3993 | 0.4065 | +0.0071 [-0.0024, +0.0224] (2 up, 1 down) |
| CASMI 2017 | key row: stratum, annotated answer | 16 | 0.3985 | 0.4089 | +0.0104 [+0.0000, +0.0295] (2 up, 0 down) |
| CASMI 2017 | stratum, PubChem-only answer | 4 | 0.4028 | 0.3968 | -0.0060 [-0.0179, +0.0000] (0 up, 1 down) |

- **The forecast** (the repository's: the board has moved by 0.26 to 0.57 of the key row's gain): +0.003 to +0.007,
  from 0.409 to 0.412 to 0.416. That is under the board's noise of 0.03.
- **The manager's regression over the ten scored pipelines** (0.44 × the key row's change + 0.63 × the PubChem-only
  row's; not the repository's rule): +0.0028 [-0.0052, +0.0115].
- **The PubChem-only row moves, as the guard warned.** By the stage's own class of the answer (information, after the
  reading): the 125 answers the stage calls PubChem-only lose -0.0091 (10 up, 14 down), because flagged annotated
  competitors rise past them; the 13 annotated by other flags only lose -0.077 (0 up, 5 down); the 7 that are flagged
  gain +0.179 (3 up). Every key-row answer inside the kept 100 that the stage annotates is flagged (154 of 154).
- **Disclosed second reading (information, not a choice):** the demotion form, read after the first reading, because
  the guard could not tell the two forms apart (the build's class labels). Key row +0.0111 [+0.0031, +0.0213] (14 up,
  0 down); PubChem-only answers -0.0040 [-0.0182, +0.0082] (15 up, 7 down); whole dataset +0.0043; the manager's
  regression +0.0024. It is no better. The first reading is the one that counts.

## The set in the stage

**`ranker-glacier-fragments-analogues-npflag`**: the default set's block, entry for entry, with `npflag` = log 30 and
`npflag_before_shortlist` false. It is written by `scripts/annotated_subclass.py write-set` from the record. The stage
reads the flags from the candidates it already reads, multiplies the division into the prior's spread, and records
`config.natural_product_flags`. A weights file may not name `npflag` (a shipped set's weight only).

The stage end to end, library off, on the baseline's candidates, cosine caches and GLACIER's stores (4 processes). Its
board-like place equals the harness's on every molecule of the four datasets run (0 differ). The default set through
the changed stage writes the baseline's `ranked.parquet` unchanged on Enveda natural products (every row and value).

| dataset | molecules | default | the set | paired difference [95 %] | annotated candidates flagged | stage seconds |
|---|---:|---:|---:|---|---:|---:|
| Enveda natural products, never seen (folds 0 to 4) | 168 | 0.8304 | 0.8347 | +0.0043 [+0.0001, +0.0119] (4 up, 0 down) | 10,783 of 14,759 | 64.7 |
| TIMS Bench plant standards | 17 | 0.8824 | 0.9118 | +0.0294 [+0.0000, +0.0882] (1 up, 0 down) | 1,175 of 1,572 | 27.0 |
| CASMI 2022 transfer | 468 | 0.4132 | 0.4180 | +0.0048 [-0.0017, +0.0118] (38 up, 20 down) | 46,169 of 54,952 | 93.2 |
| CASMI 2017 | 164 | 0.7082 | 0.7151 | +0.0069 [+0.0009, +0.0170] (9 up, 1 down) | 22,515 of 25,749 | 39.6 |

The weight is the cap on every development fold, so the development rows read the same weight as the cross-fitted
reading. Public natural products was not run through the stage (the harness's reading only).

## The cost on Kaggle

- **Files**: none new. The flags are columns of the isomer index the stage already reads. `code.zip` ships
  `annotation_kind.py` and the set's file as it ships every module and set.
- **Time**: the division over every candidate costs about 0.04 s for 400 molecules (1.84 million candidates: 0.138 s
  against 0.103 s for the default's prior, on this box). The shortlist does not move, so GLACIER simulates nothing
  new.

## What this does not settle

- **Annotated answers without the flag.** The development folds hold none. On the guard they lose 0.032 each on
  average, and on CASMI 2022 transfer the 13 such answers of the PubChem-only row lose 0.077. The cap of 30 limits that
  loss; it was chosen by the rule, not measured against it. If the hidden test holds many such answers (drugs,
  pesticides, industrial products annotated in PubChemLite, ChEBI or NORMAN), the set loses there.
- **Stage-PubChem-only answers** lose about 0.009 under both forms tried, on the guard (stress set, flat) and on CASMI
  2022 transfer. A form that keeps them would have to leave the flagged candidates' prior against the PubChem-only
  class unchanged and raise nothing; the demotion form does that but costs the unflagged annotated answers more.
- **Stacking with natural-product-likeness** (the set `-nplike`, which gains +0.004 on the PubChem-only row) was not
  read.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py prepare --processes 5   # exp-structure-prior's tables (or copy its build/structure_prior)
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py np-all                  # its every-candidate NP-likeness
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py prepare
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py develop
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py before
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py choose
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py guard --variant "npf|cap30|flat" [--form demote]
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py develop-form --variant "npf|cap30|flat" --form demote
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py external --variant "npf|cap30|flat"   # once
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py record && .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py write-set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py stage --datasets enveda_natural_products timsbench_plant_standards casmi2022_transfer casmi2017

# Follow-up: the library flag as a prior, its weight derived from base rates (17 November 2026)

The manager asked for one more binary column in the class-share form: `in_library`. The weight is derived from base
rates, not fitted. The stage reads `in_library` nowhere by design, because every development answer is a library
molecule. **The result: it does not gain.** On CASMI 2022 transfer the whole dataset loses -0.0048 [-0.0120, +0.0020],
and the key row loses -0.0266 [-0.0421, -0.0138] (0 up, 47 down). No set is written. Script:
[`scripts/library_prior.py`](scripts/library_prior.py); record: [library_prior.json](library_prior.json).

## The derivation (registered in commit `22527119`, before any reading of ranks)

- **The form.** Inside a class, the class's share is divided in proportion to exp(w × in_library). With a share p_k of
  the class's answers being library molecules, and a share f_k of the class's wrong candidates carrying the flag,
  w_k = log(odds(p_k) / odds(f_k)). At that weight the flagged candidates of a typical molecule hold p_k of the class's
  share.
- **The candidate lists**: CASMI 2022 transfer and Enveda natural products, 635 molecules, the answers left out. A
  median molecule has 2,813 candidates, 7 of them library molecules (90th percentile 38).
  - Annotated class: 3,848 of 69,078 candidates carry the flag. The share is 0.0557 pooled, and the median over the 535
    molecules that have one is 0.0575 (f_annotated).
  - PubChem-only class: **7,644 of 2,425,197 candidates carry the flag**. The share is 0.0032 pooled, and the median
    over the 404 molecules that have one is 0.0015.
- **"Most library molecules are annotated" does not hold for the candidates.** Only 33.5 % of library-flagged
  candidates are annotated. Dividing p between the classes by that mix gives:
  - annotated: p_annotated = 0.10 at p = 0.20, so w = 0.61;
  - PubChem-only: p = 0.40, so **w = 6.07**: 40 % of that class's third goes to 0.15 % of its candidates.
- **The registered form.** The hidden test's answers are natural products, and the premise was that library answers
  are annotated. So the registered form takes every library answer as annotated: p_annotated = p / (2/3), and the
  PubChem-only class is untouched.
  - **w = 1.95 at p = 0.20.** As sensitivity: 1.56 at 0.15 and 2.60 at 0.30.
  - The both-classes form at 0.20 (w 0.61 and 6.07) is read beside it as information.
- **The answer's own flag.** The index's `in_library` is built from the whole cleaned library. It is set for 100 % of
  the development answers (Enveda natural products, Public natural products, GNPS timsTOF stress), whatever the
  condition hides. On CASMI 2022 transfer it is set for 19.6 % of the answers, and 20.1 % have a surviving reference.
  - The harness sets the answer's flag by the condition. Under `twins` (board-like) it is true only when
    n_target_references_surviving > 0. Under `noref` it is false.
  - Every other candidate keeps the index's flag, and the class sums count the answer with its overridden flag.
  - Under `noref` the library hits are formula-only's with every reference hidden. The harness reproduces the default
    in both conditions (0 molecules differ).

## Development (flattered: it cannot choose)

Never-seen molecules of folds 0 to 4. "Mix at 20 %" = 0.2 × the twins reading on the molecules with a surviving
reference (978 of 1,012) + 0.8 × the noref reading on all.

| variant | w_annotated | twins: Enveda (168) | twins: Public NP (844) | noref: Enveda | noref: Public NP | mix at 20 % |
|---|---:|---|---|---|---|---:|
| p = 0.15 | +1.56 | +0.0263 [+0.0115, +0.0447] (15 up, 0 down) | +0.0425 [+0.0342, +0.0518] (164 up, 6 down) | -0.0444 [-0.0647, -0.0259] (0 up, 30 down) | -0.0373 [-0.0459, -0.0293] (0 up, 186 down) | -0.0224 |
| **p = 0.20 (registered)** | +1.95 | +0.0321 [+0.0155, +0.0511] (17 up, 0 down) | +0.0482 [+0.0393, +0.0577] (167 up, 8 down) | -0.0459 [-0.0651, -0.0275] (0 up, 31 down) | -0.0444 [-0.0529, -0.0361] (0 up, 219 down) | **-0.0261** |
| p = 0.30 | +2.60 | +0.0369 [+0.0185, +0.0603] (17 up, 0 down) | +0.0575 [+0.0476, +0.0685] (179 up, 9 down) | -0.0529 [-0.0763, -0.0322] (0 up, 35 down) | -0.0614 [-0.0722, -0.0517] (0 up, 273 down) | -0.0366 |
| p = 0.20 + npflag | +1.95 | +0.0380 [+0.0184, +0.0599] (18 up, 0 down) | +0.0525 [+0.0423, +0.0626] (172 up, 6 down) | -0.0383 [-0.0583, -0.0206] (4 up, 28 down) | -0.0317 [-0.0418, -0.0218] (54 up, 191 down) | -0.0157 |
| p = 0.20, both classes | +0.61 (PubChem-only +6.07) | +0.0088 [-0.0024, +0.0203] (11 up, 2 down) | +0.0179 [+0.0127, +0.0235] (121 up, 8 down) | -0.0180 [-0.0322, -0.0070] (2 up, 16 down) | -0.0153 [-0.0211, -0.0103] (17 up, 95 down) | -0.0091 |
| npflag alone (the set) | 0 | +0.0043 [+0.0001, +0.0120] (4 up, 0 down) | +0.0077 [+0.0041, +0.0122] (47 up, 0 down) | +0.0064 [+0.0010, +0.0142] (7 up, 0 down) | +0.0140 [+0.0091, +0.0195] (83 up, 0 down) | +0.0116 |

When the answer's references are there, the prior gains +0.03 to +0.06. When they are hidden, it loses 0.04 to 0.06,
with almost no molecule going up. At 20 % of molecules with references, every library variant loses.

## The guard (GNPS timsTOF stress, never seen, folds 0 to 4, twins; 50 % have a surviving reference)

| variant | annotated answers (1,841) | PubChem-only answers (500) | answer with a surviving reference (1,181) |
|---|---|---|---|
| p = 0.15 | +0.0075 [+0.0048, +0.0105] (58 up, 5 down) | +0.0014 [-0.0016, +0.0050] (10 up, 6 down) | +0.0127 [+0.0084, +0.0172] (66 up, 2 down) |
| **p = 0.20** | +0.0091 [+0.0059, +0.0125] (58 up, 5 down) | +0.0017 [-0.0015, +0.0056] (10 up, 7 down) | +0.0154 [+0.0107, +0.0209] (66 up, 2 down) |
| p = 0.30 | +0.0108 [+0.0075, +0.0144] (59 up, 5 down) | +0.0030 [-0.0009, +0.0073] (12 up, 7 down) | +0.0187 [+0.0131, +0.0247] (68 up, 2 down) |
| p = 0.20 + npflag | +0.0119 [+0.0085, +0.0157] (66 up, 3 down) | -0.0051 [-0.0120, +0.0013] (18 up, 15 down) | +0.0179 [+0.0121, +0.0240] (73 up, 7 down) |
| p = 0.20, both classes | +0.0027 [+0.0012, +0.0043] (43 up, 5 down) | +0.0133 [+0.0032, +0.0241] (24 up, 18 down) | +0.0127 [+0.0084, +0.0174] (66 up, 2 down) |

No warning: half of the guard's answers have references.

## The external check (read once; board-like, twins hidden; p = 0.20 registered, the rest disclosed beside it)

An earlier call of `external` stopped on a programming error after checking the default and before any variant was
read. The reading below is the first.

CASMI 2022 transfer, paired against the default:

| row | molecules | p = 0.20 (registered) | p = 0.15 | p = 0.30 | p = 0.20 + npflag | p = 0.20, both classes |
|---|---:|---|---|---|---|---|
| whole dataset | 468 | **-0.0048 [-0.0120, +0.0020] (25 up, 52 down)** | -0.0051 [-0.0115, +0.0007] | -0.0086 [-0.0177, +0.0001] | -0.0026 [-0.0112, +0.0064] | -0.0058 [-0.0116, -0.0011] |
| stratum: never seen, no reference left | 373 | -0.0120 [-0.0190, -0.0063] | -0.0109 | -0.0185 | -0.0095 | -0.0093 |
| **key row** (stratum, annotated answer) | 172 | **-0.0266 [-0.0421, -0.0138] (0 up, 47 down)** | -0.0232 [-0.0376, -0.0114] | -0.0376 [-0.0553, -0.0223] | -0.0174 [-0.0332, -0.0021] | -0.0092 [-0.0199, -0.0020] |
| stratum, PubChem-only answer | 201 | +0.0005 [-0.0012, +0.0022] (15 up, 5 down) | -0.0004 | -0.0022 | -0.0029 | -0.0094 |
| answer with a surviving reference | 94 | +0.0236 [+0.0053, +0.0476] (10 up, 0 down) | +0.0176 | +0.0305 | +0.0249 | +0.0080 |
| among them, answer not promoted by the library rule | 32 | +0.0694 [+0.0149, +0.1403] (10 up, 0 down) | +0.0518 | +0.0895 | +0.0731 | +0.0234 |
| the manager's regression (0.44 × key + 0.63 × PubChem-only) | | -0.0114 | -0.0104 | -0.0179 | -0.0094 | -0.0100 |

CASMI 2017 (164; 88 % of its answers have a surviving reference) at p = 0.20: whole dataset +0.0415 [+0.0203,
+0.0660] (24 up, 3 down); key row (16) -0.0329 [-0.0960, +0.0000]; answer with a surviving reference (144) +0.0509;
among them not promoted (51) +0.1438 [+0.0844, +0.2152].

- **The molecules the prior exists for gain.** 94 answers of CASMI 2022 transfer have a surviving reference (not 76:
  that count is n_target_references_surviving > 0 over the whole dataset; 72 of them were seen by the ranker). The
  library rule already promotes 62 of them. The other 32 gain +0.069, 10 up and 0 down.
- **Everyone else pays more.** On the 172 key-row answers, which have no library spectrum, library candidates of the
  answer's formula rise past them: 47 down and 0 up. With 20 % of the answers in the library, the whole dataset loses at
  every assumed share. The weight that matches the base rate gives the library candidates their share of the
  probability. It does not make the order better: a misplaced library candidate costs a non-library answer a whole
  place, and a library answer usually holds its place already.
- **The step-5 rule** (whole dataset gains and the key row does not lose beyond its interval): **not met** at 0.20. Not
  met either at any sensitivity value, stacked or not. No set is written, and the stage is unchanged by this follow-up.
- **The public board.** By the key row's rule, the forecast is a loss: 0.26 to 0.57 of -0.027, so -0.007 to -0.015.
  The archive's lower bound of 16 % to 19 % of hidden answers with public spectra is near CASMI 2022 transfer's 20 %,
  where the whole dataset already loses.

Reproduce: `scripts/library_prior.py prepare`, `derive`, `develop`, `guard`, `external` (after `annotated_subclass.py
prepare`).

# Second follow-up: COCONUT's own fields on top of npflag (17 November 2026, evening)

The idea: a test set is made of standards somebody could obtain. So a compound that many collections hold, that has a
CAS number, or that is in a vendor's catalogue may be likelier to be the answer. Script:
[`scripts/coconut_fields.py`](scripts/coconut_fields.py); record: [coconut_fields.json](coconut_fields.json).

**The result: nothing to ship.** The development reading chose membership in the ZINC NP collection (weight 3.17, on
top of npflag). On CASMI 2022 transfer's key row it loses against npflag: -0.0119 [-0.0458, +0.0211] (23 up, 58 down).
Against the default it reads +0.0009 there. The set rule (beat npflag on the key row) is not met, so no set is written.

## The table and the join

- **The table**: `data/coconut/coconut_csv-10-2026.csv`, read with pandas. It has 738,794 rows and 479,690 keys.
- **The join.** The index's key is the competition key: the first InChIKey block of the stereo-free canonical tautomer,
  computed from the SMILES (`pipeline/formula_to_isomer/README.md`, step 5). COCONUT's rows are joined by the first
  block of their standard InChIKey. **89 % to 92 % of the in_coconut candidates are matched** (Enveda natural products
  89.3 %, Public natural products 90.4 %, CASMI 2022 transfer 89.6 %). Two causes are possible: RDKit's tautomer step
  changes the connectivity, or the index was built from another COCONUT release. An unmatched candidate reads 0 in
  every column. A key held by several rows takes the union of their collections, organisms and DOIs, any CAS number,
  any vendor-like synonym and the highest annotation level.
- **Collections**: 70 distinct names (counts in the record). The commonest are Super Natural II (311,885 rows),
  Wikidata Natural Products, Supernatural3, NPASS, ZINC NP (78,670), FooDB and InterBioScreen Ltd.
  - **Vendor catalogues among them**: InterBioScreen Ltd (59,236), AnalytiCon Discovery NPs (3,786), PhytoLab phyproof
    Reference Substances (1,086), Specs Natural Products (615), Indofine Chemical Company (39).
  - **Spectral collections**: GNPS (6,159), ReSpect, Spektraris NMR. These carry library membership, so they are not
    used.
- **A vendor-like synonym**: a catalogue number of AKos, an MDL number, MedChemExpress, ChemScene, Vitas-M or the NIH
  screening library (92,036 rows). "Obtainable" means a vendor-like synonym or a vendor's collection.

## Composition (answer-only against winner-only, under the default, before any fit)

The pairs: the answer at places 2 to 100 of the default's kept list (by score, library off), against the first
annotated candidate placed above it. There are 46 such pairs among the development answers without a PubMed record
(32 with both keys in the table) and 112 on CASMI 2022 transfer's key row (96).

| column | development, no PubMed record: answer only / winner only | CASMI 2022 transfer key row: answer only / winner only |
|---|---|---|
| **2 or more collections** | 0.217 / 0.087 | 0.259 / 0.054 |
| **3 or more collections** | 0.283 / 0.217 | 0.304 / 0.116 |
| 5 or more collections | 0.196 / 0.196 | 0.250 / 0.152 |
| has a CAS number | 0.109 / 0.239 | 0.223 / 0.098 |
| **vendor-like synonym** | 0.196 / 0.174 | 0.357 / 0.107 |
| **obtainable** (vendor synonym or vendor collection) | 0.304 / 0.196 | 0.375 / 0.116 |
| annotation level 4 or more | 0.130 / 0.196 | 0.277 / 0.196 |
| has a DOI | 0.152 / 0.348 | 0.259 / 0.098 |
| 2 or more organisms | 0.152 / 0.304 | 0.312 / 0.161 |
| **in Super Natural II** | 0.326 / 0.109 | 0.286 / 0.071 |
| **in Supernatural3** | 0.065 / 0.000 | 0.036 / 0.009 |
| **in ZINC NP** | 0.435 / 0.043 | 0.179 / 0.143 |
| in NPASS | 0.043 / 0.261 | 0.348 / 0.179 |
| vendor's collection | 0.283 / 0.087 | 0.054 / 0.134 |
| spectral collection (a library flag) | 0.283 / 0.109 | 0.000 / 0.080 |

**Favour the answer in both populations** (bold; the same with both keys in the table): 2+ collections, 3+
collections, a vendor-like synonym, obtainable, Super Natural II, Supernatural3, ZINC NP.

The documentation columns (CAS number, DOI, organisms, annotation level) favour the answer on CASMI 2022 and the
*winner* on the undocumented development answers. That is the documentation habit again.

## Development (on top of npflag; fitted on the answers without a PubMed record only, cross-fitted)

The rule was written in commit `92b373e2` before any fit. Each row is the change against npflag alone, paired by
molecule. npflag alone against the default reads +0.0075. The cap of 30 is shown; the caps bind only for ZINC NP.

| column | weight (every fold) | spread over the held-out folds | pooled (1,029) | 0 records (104) | 1-9 | 10-99 | 100+ | pseudo-PubChem-only view |
|---|---:|---|---|---|---:|---:|---:|---|
| 2+ collections | +0.72 | +0.63 to +0.86 | +0.0037 [+0.0007, +0.0069] (60 up, 11 down) | +0.0012 [+0.0000, +0.0028] (6 up, 1 down) | -0.0014 | +0.0091 | +0.0056 | +0.0006 [-0.0001, +0.0014] |
| 3+ collections | +0.46 | +0.27 to +0.58 | +0.0067 [+0.0032, +0.0108] (73 up, 11 down) | +0.0007 [-0.0002, +0.0017] (4 up, 3 down) | +0.0062 | +0.0080 | +0.0079 | -0.0001 [-0.0009, +0.0006] |
| vendor-like synonym | +0.66 | +0.46 to +1.02 | +0.0111 [+0.0071, +0.0156] (71 up, 22 down) | +0.0010 [-0.0002, +0.0025] (5 up, 3 down) | +0.0130 | +0.0170 | +0.0091 | -0.0002 [-0.0008, +0.0004] |
| obtainable | +1.10 | +0.96 to +1.45 | +0.0217 [+0.0153, +0.0285] (119 up, 18 down) | +0.0034 [-0.0000, +0.0072] (8 up, 3 down) | +0.0315 | +0.0223 | +0.0181 | +0.0002 [-0.0007, +0.0010] |
| Super Natural II | +1.08 | +0.70 to +1.37 | +0.0064 [+0.0021, +0.0110] (84 up, 16 down) | -0.0075 [-0.0231, +0.0015] (7 up, 5 down) | +0.0029 | +0.0109 | +0.0106 | +0.0010 [-0.0005, +0.0022] |
| Supernatural3 | +0.55 | -0.14 to +0.90 | -0.0002 [-0.0023, +0.0020] (6 up, 24 down) | -0.0002 | -0.0005 | -0.0009 | +0.0004 | +0.0004 [+0.0001, +0.0008] |
| **ZINC NP** | +3.17 | +2.84 to +3.40 | +0.0257 [+0.0168, +0.0349] (130 up, 53 down) | **+0.0322 [+0.0118, +0.0571] (15 up, 3 down)** | +0.0349 | +0.0150 | +0.0220 | +0.0072 [+0.0035, +0.0112] |
| 2+ collections and obtainable | +0.44, +0.97 | +0.34 to +0.64; +0.80 to +1.34 | +0.0217 [+0.0157, +0.0281] (123 up, 19 down) | +0.0078 [+0.0007, +0.0187] (10 up, 3 down) | +0.0285 | +0.0224 | +0.0194 | +0.0004 [-0.0005, +0.0013] |

ZINC NP by cap, against npflag:

| cap | weight | pooled | 0 records | pseudo view |
|---|---:|---|---|---:|
| 3 | +1.10 | +0.0178 (102 up, 23 down) | +0.0059 | -0.0002 |
| 10 | +2.30 | +0.0262 (126 up, 42 down) | +0.0220 | +0.0028 |
| 30 | +3.17 | +0.0257 (130 up, 53 down) | +0.0322 | +0.0072 |
| none | +3.17 | +0.0256 (130 up, 53 down) | +0.0322 | +0.0074 |

**The choice** (commit `9b0ef40b`, before the guard and the external check): **ZINC NP, cap 30, w = 3.17**. It is
the best on the answers without a PubMed record (+0.032). Its pooled reading does not lose, its pseudo view does not
lose, and it favoured the answer in both populations. Supernatural3 was excluded (its pooled reading loses). Cap 30 and
none tie; cap 30 has the larger pooled reading.

ZINC NP is a list of purchasable natural products. The development libraries are mostly measured standards, so the
development answers are in ZINC NP far more often than their winners (0.435 against 0.043 among the undocumented
pairs). On CASMI 2022 transfer the gap is small (0.179 against 0.143).

## The guard and the external check (read once)

**The guard** (GNPS timsTOF stress, never seen, folds 0 to 4), against npflag:
- annotated answers: -0.0007 [-0.0025, +0.0012] (13 up, 33 down);
- PubChem-only answers: -0.0020 [-0.0057, +0.0010] (9 up, 10 down).

Against the default: +0.0027 and -0.0112.

| dataset | row | molecules | default | npflag | ZINC NP on npflag | against the default | against npflag |
|---|---|---:|---:|---:|---:|---|---|
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4180 | 0.4150 | +0.0018 [-0.0134, +0.0175] (79 up, 74 down) | -0.0030 [-0.0177, +0.0103] (68 up, 70 down) |
| CASMI 2022 transfer | stratum: never seen, no reference left | 373 | 0.3184 | 0.3220 | 0.3157 | -0.0027 [-0.0207, +0.0150] (70 up, 73 down) | -0.0062 [-0.0242, +0.0104] (62 up, 68 down) |
| CASMI 2022 transfer | **key row** | 172 | 0.3784 | 0.3912 | 0.3793 | +0.0009 [-0.0327, +0.0351] (30 up, 55 down) | **-0.0119 [-0.0458, +0.0211] (23 up, 58 down)** |
| CASMI 2022 transfer | stratum, PubChem-only answer | 201 | 0.2671 | 0.2627 | 0.2613 | -0.0058 [-0.0220, +0.0108] (40 up, 18 down) | -0.0014 [-0.0162, +0.0121] (39 up, 10 down) |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7151 | 0.7441 | +0.0359 [+0.0148, +0.0588] (25 up, 8 down) | +0.0290 [+0.0097, +0.0503] (21 up, 9 down) |
| CASMI 2017 | key row | 16 | 0.3985 | 0.4089 | 0.4468 | +0.0484 [-0.0202, +0.1511] (4 up, 3 down) | +0.0379 [-0.0272, +0.1327] (2 up, 3 down) |

- **The forecasts against the default.** The key-row rule gives 0.26 to 0.57 × +0.0009, about 0: the board stays near
  0.409. The manager's regression over the ten scored pipelines (0.44 × the key row + 0.63 × the PubChem-only row) gives
  -0.0033; against npflag it gives -0.0061.
- **It moves many molecules both ways.** On CASMI 2022 transfer's key row, 23 go up and 58 go down against npflag, so
  the development gain does not transfer. CASMI 2017, whose answers are often commercial standards, gains +0.029 on the
  whole dataset against npflag.
- **No set.** It does not beat npflag on the key row. Had it qualified, it would ship a table of key → ZINC NP
  membership: 61,291 keys, about 1.0 MB as a parquet (measured). The stage would read it beside the candidates,
  joined by key, in the annotated class's spread, as npflag reads the index's flags.

Reproduce: `scripts/coconut_fields.py table`, `match`, `composition`, `develop`, `choose`, `guard`, `external` (after
`annotated_subclass.py prepare`).

## Last reading: "2 or more collections AND obtainable" at a low weight (17 November 2026, 20:20)

One binary column on top of npflag: the compound is in two or more COCONUT collections *and* has a vendor-like synonym
or is in a vendor's collection. The weight was fitted on the development answers without a PubMed record and capped at
log 3 on purpose, because ZINC NP failed at 3.17. The rule was committed before any reading (`b38ab760`).

**Disclosed.** This is the second column of this family read on the external check today; ZINC NP was the first.
The lead came from my report after that reading, which listed "obtainable" and "2+ collections" from the development
table alone. The column was also among those that favoured the answer in CASMI 2022 transfer's key-row pairs at the
composition step (0.375 answer-only against 0.116 winner-only for "obtainable"). That step used CASMI 2022 transfer's
pairs by design, so this external reading is not fully independent of CASMI 2022. CASMI 2017 is the cleaner check.

**Development** (against npflag; the weight is the cap, 1.10, on most folds: 0.98 to 1.10):
- pooled +0.0215 [+0.0152, +0.0278] (120 up, 19 down);
- **answers without a PubMed record +0.0035 [-0.0001, +0.0073] (8 up, 3 down)**;
- Enveda natural products +0.0184 (12 up, 1 down);
- pseudo-PubChem-only view +0.0006 [-0.0001, +0.0012].

Against the default: pooled +0.0289, without a PubMed record +0.0051. The rule's conditions hold (above 0, the pooled
reading does not lose).

**The guard** (against npflag): annotated answers +0.0023 [+0.0008, +0.0041] (38 up, 9 down); PubChem-only answers
+0.0010 [-0.0007, +0.0036] (3 up, 4 down). Against the default: +0.0057 and -0.0082.

**The external check (read once):**

| dataset | row | molecules | default | npflag | the column on npflag | against the default | against npflag |
|---|---|---:|---:|---:|---:|---|---|
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4180 | 0.4360 | +0.0228 [+0.0116, +0.0344] (77 up, 31 down) | +0.0180 [+0.0092, +0.0283] (58 up, 25 down) |
| CASMI 2022 transfer | stratum: never seen, no reference left | 373 | 0.3184 | 0.3220 | 0.3450 | +0.0266 [+0.0129, +0.0407] (69 up, 29 down) | +0.0231 [+0.0120, +0.0342] (54 up, 24 down) |
| CASMI 2022 transfer | **key row** | 172 | 0.3784 | 0.3912 | 0.4399 | **+0.0615 [+0.0370, +0.0882] (54 up, 16 down)** | **+0.0487 [+0.0245, +0.0730] (43 up, 20 down)** |
| CASMI 2022 transfer | stratum, PubChem-only answer | 201 | 0.2671 | 0.2627 | 0.2638 | -0.0033 [-0.0138, +0.0080] (15 up, 13 down) | +0.0011 [-0.0007, +0.0034] (11 up, 4 down) |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7151 | 0.7262 | +0.0180 [+0.0061, +0.0320] (17 up, 5 down) | +0.0111 [+0.0025, +0.0232] (13 up, 6 down) |
| CASMI 2017 | stratum: never seen, no reference left | 20 | 0.3993 | 0.4065 | 0.4155 | +0.0162 [-0.0012, +0.0375] (3 up, 1 down) | +0.0090 [+0.0000, +0.0264] (2 up, 0 down) |
| CASMI 2017 | key row | 16 | 0.3985 | 0.4089 | 0.4202 | +0.0217 [+0.0000, +0.0512] (3 up, 0 down) | +0.0113 [+0.0000, +0.0321] (2 up, 0 down) |
| CASMI 2017 | stratum, PubChem-only answer | 4 | 0.4028 | 0.3968 | 0.3968 | -0.0060 [-0.0179, +0.0000] (0 up, 1 down) | +0.0000 (0 up, 0 down) |

- **The forecasts against the default (0.409).**
  - The key-row rule: 0.26 to 0.57 × +0.0615 = +0.016 to +0.035, so **0.425 to 0.444**.
  - The manager's regression over the ten scored pipelines (0.44 × key row + 0.63 × PubChem-only row; not the
    repository's rule): +0.025 against the default, +0.022 against npflag.
  - The key-row gain is the largest of any change read on this branch. Part of the column's choice rested on CASMI 2022
    transfer's pairs (above), so treat the forecast as optimistic. CASMI 2017 gains too, +0.011 against npflag.
- **The set rule** (beat npflag on the key row with more molecules up than down, no loss on the PubChem-only row beyond
  its interval): **met** (43 up, 20 down; PubChem-only +0.0011).
- **What would ship**: a table of the competition keys that carry the column. It is built from COCONUT's CSV by
  `scripts/coconut_fields.py table` (91 % of in_coconut candidates matched by the InChIKey's first block). The stage
  would read it beside the candidates, joined by key, into the annotated class's division: a weight of log 3 for a
  flagged key, multiplied with npflag's spread. The Kaggle notebook would attach it as a small dataset file.

### The set `ranker-glacier-fragments-analogues-npflag-obtainable`

The rule is met, so the column is a set. It holds `-npflag`'s block entry for entry and `npobt` = log 3, written by
`scripts/coconut_fields.py write-set` from the record. The scorer `npobt` (`annotation_kind.py`, OBTAINABLE_RULE)
reads a table of keys: `isomer_rank/coconut_obtainable.parquet` under the built inputs (60,818 keys, 1,005,675 bytes),
built from COCONUT's CSV by `coconut_fields.py obtainable-table`. On this branch it is in the worktree's own build/,
which the stage finds when the main checkout's build/ lacks it; `stage.run(obtainable=...)` names another. The
`npobt` spread multiplies npflag's inside the annotated class, after the shortlist. A weights file may not name
`npobt`.

**The stage end to end** (library off; the baseline's candidates, cosine caches and GLACIER's stores) places every
molecule as the harness does, on all three datasets run (0 differ):

| dataset | molecules | default | the set | paired difference against the default | annotated candidates marked | stage seconds (5 processes) |
|---|---:|---:|---:|---|---:|---:|
| Enveda natural products, never seen (folds 0 to 4) | 168 | 0.8304 | 0.8531 | +0.0227 [+0.0088, +0.0408] (13 up, 1 down) | 1,485 | 21.8 |
| CASMI 2022 transfer | 468 | 0.4132 | 0.4360 | +0.0228 [+0.0118, +0.0352] (77 up, 31 down) | 3,847 | 38.0 |
| CASMI 2017 | 164 | 0.7082 | 0.7262 | +0.0180 [+0.0064, +0.0317] (17 up, 5 down) | 2,376 | 20.8 |

After this change, the default set run through the stage still writes the baseline's `ranked.parquet` unchanged on
Enveda natural products (every row and value). The tests of the changed files pass, except
`test_a_simulation_made_by_the_stage_is_the_store_s`, which fails on the base branch too.

**What would ship to Kaggle**: the table of keys (1.0 MB), as a file of an attached dataset or inside the index's
dataset, plus `annotation_kind.py` and the set's file in `code.zip`. The notebook's upload does not attach the table
yet (not done). The time is one `is_in` over the candidates' keys, well under a second for 400 molecules (not
measured on Kaggle).

**Caution.** This column was found through the composition step, which used CASMI 2022 transfer's key-row pairs, and
it was the second of its family read on the external check today. CASMI 2017's +0.011 against npflag is the cleaner
evidence. A board submission is the test.

### Diagnostic, made after the reading: does the AnalytiCon collection carry the gain?

CASMI 2022's natural products were bought from AnalytiCon, and "obtainable" counts COCONUT's AnalytiCon collection
(3,786 rows) as a vendor's collection. This diagnostic asks whether the flag reaches CASMI 2022's answers through that
collection. It is not a new candidate: the set and its reading stay as recorded. Script: `coconut_fields.py
diagnostic`; record: `build/coconut_fields/diagnostic_analyticon.json`, copied into
[coconut_fields.json](coconut_fields.json).

**How the flag is carried.** The routes overlap: a key can carry the flag by several.

| population | n | carry the flag | **only because of AnalytiCon** | through a vendor-like synonym | through another vendor's collection | in the AnalytiCon collection at all |
|---|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer key row: answers | 172 | 74 | **3** | 71 | 0 | 7 |
| key row: first-placed annotated rival (answer at places 2 to 100) | 112 | 27 | 2 | 24 | 4 | 12 |
| development answers without a PubMed record | 104 | 39 | **12** | 27 | 0 | 36 |
| development, no PubMed record: first-placed annotated rival | 46 | 13 | 2 | 11 | 1 | 8 |

On CASMI 2022 transfer the flag reaches the answers almost entirely through a vendor-like synonym (AKos, MDL,
MedChemExpress, ChemScene, Vitas-M or NIH screening-library numbers). The AnalytiCon collection holds only 7 of the 172
answers, and only 3 would lose the flag without it. The AnalytiCon channel matters more on the development answers (12
of 39).

**The reading with the AnalytiCon collection not counted as a vendor** (everything else as recorded, the same weight,
log 3; development read at that fixed weight, not cross-fitted):

| row | n | as recorded: against the default | as recorded: against npflag | without AnalytiCon: against the default | without AnalytiCon: against npflag |
|---|---:|---|---|---|---|
| CASMI 2022 transfer key row | 172 | +0.0615 [+0.0365, +0.0878] (54 up, 16 down) | +0.0487 [+0.0265, +0.0730] (43 up, 20 down) | +0.0581 [+0.0339, +0.0832] (52 up, 16 down) | **+0.0453 [+0.0233, +0.0702] (42 up, 21 down)** |
| CASMI 2022 transfer PubChem-only row | 201 | -0.0033 [-0.0144, +0.0088] (15 up, 13 down) | +0.0011 [-0.0006, +0.0033] (11 up, 4 down) | -0.0033 [-0.0144, +0.0078] (15 up, 13 down) | +0.0011 [-0.0007, +0.0034] (11 up, 3 down) |
| CASMI 2022 transfer whole dataset | 468 | +0.0228 [+0.0116, +0.0344] (77 up, 31 down) | +0.0180 [+0.0092, +0.0283] (58 up, 25 down) | +0.0214 [+0.0098, +0.0328] (74 up, 31 down) | +0.0166 [+0.0073, +0.0263] (56 up, 26 down) |
| CASMI 2017 whole dataset | 164 | +0.0180 [+0.0060, +0.0331] (17 up, 5 down) | +0.0111 [+0.0023, +0.0231] (13 up, 6 down) | +0.0181 [+0.0065, +0.0328] (17 up, 5 down) | +0.0112 [+0.0025, +0.0232] (12 up, 6 down) |
| development, pooled | 1,029 | +0.0291 [+0.0217, +0.0371] (142 up, 14 down) | +0.0216 [+0.0156, +0.0282] (121 up, 19 down) | +0.0258 [+0.0184, +0.0328] (130 up, 17 down) | +0.0183 [+0.0123, +0.0247] (107 up, 25 down) |
| development, no PubMed record | 104 | +0.0051 [+0.0011, +0.0097] (12 up, 2 down) | +0.0035 [+0.0002, +0.0072] (8 up, 3 down) | +0.0032 [-0.0019, +0.0078] (10 up, 2 down) | +0.0017 [-0.0027, +0.0059] (6 up, 4 down) |

**Answer.** Without the AnalytiCon collection, 93 % of the key-row gain over npflag survives (+0.0453 of +0.0487),
because CASMI 2022's answers carry the flag through vendor catalogue numbers, not through that collection. So the
gain reads "sold by a vendor", which any test set bought from vendors shares, rather than "is an AnalytiCon
compound". For a set from other suppliers, the readings without that channel are the guide: CASMI 2017 +0.011 over
npflag, and the development answers without a PubMed record +0.002 [-0.003, +0.006]. That is a gain of the order of
+0.002 to +0.011, not +0.045, unless the hidden test's standards are as consistently catalogue compounds as CASMI 2022's.
