# A lower class share for PubChem-only candidates: the registration

*Written and committed on 17 November 2026, before any treatment below was run or read. The branch
`pubchem-only-share`. The rules below are fixed: no reading changes them.*

## What is tested, and why

Each candidate structure is **annotated** (listed in a natural-product or biology database: one of the flags in
`pipeline/isomer_rank/score.py`, `ANNOTATION_FLAGS`) or **PubChem-only**. The score's prior gives the PubChem-only
class of a molecule a share q of the prior and the annotated class 1 − q, each spread evenly over the molecule's
candidates of the class. q is one third (`score.Q`, the user's decision of 10 November 2026). It was never fitted.

The public board has followed the gain on annotated answers and given almost no weight to the gain on PubChem-only
answers ([joint_evidence.md](../results/isomer_rank/joint_evidence.md#what-the-board-appears-to-follow),
[board_moves.md](../results/evaluation/board_moves/board_moves.md)). Enveda natural products, the closest public set
to the hidden test, has 1 PubChem-only answer in 168. So one third may be too much. This experiment lowers the share
with everything else held, and reads what that does. It was recorded as the next experiment on 13 November 2026
([what to test next](../results/isomer_rank/joint_evidence.md#what-to-test-next-a-lower-class-share-for-pubchem-only-candidates)).

## The base

The set of weights `ranker-glacier-fragments-analogues` as shipped, at q = 1/3: the default set since the user's
decisions of 16 to 17 November 2026 (commit `4f8bead9`), public board 0.409. Its reading on the six evaluation
datasets is the branch's reading (`pipeline/results/evaluation/readings/pubchem-only-share/`, commit
`e859c748`), the readings `ranker_glacier_fragments_analogues_*`.

## The three treatments

Each is the base with one change: the class share. Nothing else changes: the shipped weights of
`ranker-glacier-fragments-analogues` (a, λ, b of the `ranker` set; c; f, l and an; the equal centring), no refit, the
same candidates, spectra, ranker, GLACIER and library rule. **No other value of the share is tried, whatever the
readings say.**

| treatment | the reading's name | the stage's options |
|---|---|---|
| the share 0.15 | `ranker_glacier_fragments_analogues__share_0p15` | `--q 0.15` |
| the share 0.05 | `ranker_glacier_fragments_analogues__share_0p05` | `--q 0.05` |
| annotated first | `ranker_glacier_fragments_analogues__annotated_first` | `--annotated-first` |

The share enters the score twice: in the final score, and in the shortlist's score (the ranker's score, which picks
each molecule's first 100 candidates for GLACIER's term and the fragment, loss and analogue terms). A lower share
moves annotated candidates into the shortlist and PubChem-only ones out of it. That is part of each treatment.

**Annotated first** is the limit of a share of 0: every annotated candidate of a molecule before every PubChem-only
one, after the library hits, and each class in the order of its own score. What `--q 0` does in the code today
(`score.class_term`): the class term of every PubChem-only candidate is minus infinity. That breaks five things:

1. The PubChem-only candidates of a molecule all score minus infinity, so their order among themselves is lost: they
   fall to the formula's rank and the index's order.
2. The shortlist fills its places beyond the annotated candidates in that same lost order, not by the ranker's score,
   so GLACIER's term and the fragment terms go to the wrong PubChem-only candidates.
3. GLACIER's term and the fragment and analogue terms of a PubChem-only candidate are lost (minus infinity plus a
   number is minus infinity).
4. A molecule with no annotated candidate scores every candidate minus infinity and is ordered by formula rank alone.
5. The probability centring (not the base's: it has the equal centring) takes a softmax of the shortlist's scores; a
   molecule whose shortlist holds PubChem-only candidates only gives NaN.

So the limit is an option of its own, off by default (`stage.py --annotated-first`, `annotated_first=True`). The score
is computed at the run's share (one third). Both the shortlist and the final order sort by the class first (annotated
before PubChem-only, after the library hits), then by the score, then by the tie rule as before. This is exactly the
limit: within one class of a molecule the class term is the same constant for every candidate whatever the share, so
the order inside each class, and the shortlist, are those that every share small enough gives. Tests check that a
run at q = 10⁻³⁰⁰ gives the same candidates, order and terms, and that the option gives the same order at q = 0.999
as at one third (`pipeline/tests/test_isomer_rank.py`; the code is commit `8e7a81b1`). The option is refused for a set
with the probability centring, whose limit would need other centring weights; and the stage refuses q ≤ 0 and q ≥ 1,
naming the option.

## How they are run

`pipeline/results/evaluation/scripts/pipeline_readings.py --q Q` or `--annotated-first` runs the default set at the
treatment with the library off, into `isomer_rank_<reading>_nolib` of the branch's tree
(`build/evaluation_runs/branches/pubchem-only-share/`), beside the base's runs, reusing its candidates and hide files.
The library conditions are assembled as for every set: `formula-only`'s promoted candidates of the condition first
(the library rule does not depend on the share), then the treatment's library-off order. `per_molecule.parquet` gets
the columns `place_<reading>_{nolib,twins,noref}`.

GLACIER's simulations: counted before any run, from each treatment's shortlist against the stores and this worktree's
cache: at most 4,760 structures over the six datasets for all three treatments together (915 for the share 0.15,
1,864 for 0.05, 4,760 for annotated first; 3,592 of them on GNPS timsTOF stress), against about 109 simulations a
second measured on this box with 8 workers, about 50 with the stage's 4
([the counts](../results/isomer_rank/pubchem_only_share_simulations.json);
[the script](../results/isomer_rank/scripts/pubchem_only_share_count.py) builds each treatment's shortlist as the stage
does and reads no answer). That takes minutes, far under the 6 hours that would have needed the user's word.

The development datasets are run first, then the external check.

## What is read

Every reading is **board-like MRR@25**: the library rule with the query's own twins hidden, an answer that only the
spectral libraries hold (unreachable) scored 0, the reciprocal of the answer's place up to 25. Each treatment is set
against the base, **paired by molecule**: the mean difference and its 95 % interval from 2,000 bootstrap resamples of
the molecules (seed 0), with the counts of molecules that move up and down.

**First, the development folds** (folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public natural
products and GNPS timsTOF stress):

- per dataset, every molecule;
- on Public natural products and GNPS timsTOF stress, the molecules the ranker never saw (`trained_on` false);
- every reading split by the answer's class (annotated, PubChem-only: the population's `pubchem_only`), with the
  number of molecules in each class.

The development reading is written to the results page and its record before the external check is read.

**Then the external check, once per treatment**: CASMI 2022 transfer's row "never seen, no reference spectrum left,
annotated answer" (the key row: the molecules the ranker never saw, reachable, with no reference spectrum left once
their own copies are hidden, whose answer is annotated: 172 molecules), the 201 PubChem-only answers of the same
stratum, and CASMI 2017 (every molecule, and by class); and, beside them, every molecule of CASMI 2022 transfer.

The script is [`pubchem_only_share.py`](../results/isomer_rank/scripts/pubchem_only_share.py), committed with this
page: `development`, then `external` (refused before `development` is written, and a second time), then `dry-run`. It
writes the record `pipeline/results/isomer_rank/pubchem_only_share.json` and the page `pubchem_only_share.md` beside it.

## The forecast rule

The board forecast of a treatment is 0.409 (the base's public score) plus a factor times its paired gain Δ on the key
row:

- at the factor **0.57** (the factor of the six earlier board moves without new GLACIER simulations): 0.409 + 0.57 Δ;
- the range at the factors **0.26 to 0.35** (what the board moved for the last two submissions, the base among them):
  0.409 + 0.26 Δ to 0.409 + 0.35 Δ.

Board differences under 0.03 are noise. The forecast is written into the results page as soon as the external check
is read, before anything else happens.

## The submission rule

At most one treatment is proposed for submission: **the one with the highest forecast at 0.57, and only if 0.57 Δ is
at least 0.03 and the key row's paired interval lies above 0**. On a tie, the larger share (0.15, then 0.05, then
annotated first): the smaller step from the base. Otherwise no treatment is proposed. Submitting is the user's call.

A weakness of the rule, stated now: it picks among three treatments on the external check, so the chosen treatment's
gain on the key row is a little flattered (the best of three readings).

## The probe reading of "annotated first"

"Annotated first" moves the answers of the two classes in opposite directions, so one board reading of it says
something about how many PubChem-only answers the hidden test holds. From the local readings: X, the paired gain on
the key row's 172 annotated answers; Y, the paired loss on the 201 PubChem-only answers of the same stratum (Y = minus
their paired difference). If the hidden test's answers are PubChem-only with a share s, and the board moves by the
factor k times each class's local gain, the board score of "annotated first" would be

    board(s) = 0.409 + k ((1 − s) X − s Y),

given at k = 0.57 (and the range at 0.26 to 0.35) for s = 0, 0.1, 0.2 and 0.3. One board score B then estimates
s = (k X − (B − 0.409)) / (k (X + Y)).

How weak that estimate is, stated now: a board difference of 0.03 is noise, and it moves the estimate of s by
0.03 / (k (X + Y)): with X + Y = 0.2 and k = 0.57 that is 0.26, about the whole range asked about. k itself is weakly
known (0.26 to 0.57 so far) and scales the answer. CASMI 2022 transfer is not the hidden test (other instruments, other
documentation). The hidden test's answers that are in no database score 0 under every treatment; they dilute X and Y
alike, and the model above ignores them. The estimate is a probe, not a rule; whether to spend a submission on it is
the user's call.

## The checks before the readings are trusted

- The base's places equal the branch's reading (`readings/pubchem-only-share/per_molecule.csv`), molecule by molecule.
- At each treatment no annotated answer ranks lower within its molecule than at the base, except through a changed
  shortlist (another candidate newly shortlisted, with GLACIER's or the fragment terms, or the answer's own fragment
  baseline changed); every such molecule is listed and explained.
- The counts by class add up to the dataset's (or the stratum's) count.

## The Kaggle path

A line in the notebook (`SHARE = None`: the shipped share; a number; or `"annotated-first"`), set by
`kaggle_upload.py notebook --share VALUE`; the options `--q` and `--annotated-first` in `pipeline/submission.py` and
`pipeline/run.py`. All off by default. A local dry run on the public test file checks that the default path writes
the same `submission.csv` as before the change, byte for byte, and that the proposed treatment (or, if none is
proposed, "annotated first") runs and passes the submission's own check. Nothing is uploaded and nothing is submitted
here.
