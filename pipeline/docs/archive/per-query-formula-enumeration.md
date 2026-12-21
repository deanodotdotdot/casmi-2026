# Per-query formula enumeration (design, 9 November 2026)

The second stage of the [refactored pipeline](../../legacy-pipeline/docs/pipeline-refactor/README.md): from a query's calibrated neutral mass to the set of
molecular formulas that mass allows. This is a design note, not policy; [POLICY.md](../../legacy-pipeline/POLICY.md) remains the
repository's policy. The stage is implemented at [`pipeline/formula/`](../formula/README.md); the first section
below records the decisions that fixed its shape and the measurements behind them, and the rest of the note is the
design discussion that preceded them, kept as written with its superseded points marked.

The governing claim is that this stage can be made **complete by construction**. Enumeration is arithmetic over
element masses, so given a mass window and element bounds it returns every formula that fits and cannot miss one.
There is therefore no generative model, no training corpus and no learned component in this stage, and the only
ways it can fail are a mis-centred window, too narrow a window, or bounds that exclude real chemistry. Each is
addressed below.

## Decisions and status (9 November 2026)

The user's decisions, after the questions the design raised, and what they changed:

| question | decision |
|---|---|
| first consumer of the formula table | the stage's own recall reading; nothing else yet |
| pool lookup | none in this stage; the pool is being reworked and is not a concept here |
| hard filters | the physical validity rules only: the element set, at least one carbon, even-electron parity, RDBE ≥ 0 and integer |
| the statistical bounds, a cap, a prior, spectrum evidence (`legacy-pipeline/predict/formula.py`'s explained, precision and llr) | none; filters are designed later, on the test and validation sets |
| window | ±10 ppm around each spectrum's neutral mass, no calibration; widened by half of the recorded precursor's last decimal, the precision read per molecule as the most decimals any of its spectra shows, or declared (added after the miss anatomy below: it recovers the foreign libraries' two-decimal labels and is 0.05 mDa, nothing, for the competition's four-decimal files) |
| several spectra of one molecule | the union of their windows, not a consensus |
| adduct hypotheses | the competition's labels as given, no alternates |
| elements | C, H, N, O, P, S, F, Cl, Br, I; As, Se, Si and B off, switchable |
| implementation | numba, in `pipeline/formula/`, the C counter kept as provenance |
| the table | parquet keyed by (molecule, formula), the formula as a packed `uint64` key with the ten counts beside it, no string column; written in parts by the workers; a per-molecule summary and a run record |
| acceptance | tier 1 without the final slice, by slice, and tier 2; the absent cohort and the temporal panel are future work |

What was measured on the way, all in [pipeline/results/formula](../results/formula/README.md) and
[pipeline/results/formula/recall_t1.json](../results/formula/recall_t1.json):

- **The adduct label is not the risk this note names below.** Of the 268 tier-1 dev spectra more than 10 ppm from their
  answer, none is explained by any other test adduct; the error is instrument noise, concentrated in the GNPS slice.
- **The physical rules cost nothing on the test-like molecules.** They remove one tier-1 answer of 2,146 (a silicon
  compound, by the element set) and ten tier-2 answers of 3,172 (six permanently charged molecules drawn as cations,
  by parity; two arsenic, one boron, one selenium).
- **The fixed policy is complete on the test-like slices.** The answer's formula is in the table for all 188 Enveda
  natural-product and TIMS-Bench molecules; the GNPS slice misses 145 of 1,958, every one a precursor mass more than
  10 ppm off, which the organisers' test cleaning removes.
- **Why the remaining misses occur** ([results](../results/formula/README.md), "Why the misses occur"): every
  window miss lies between 10 and 20 ppm, the cleaning having dropped library rows beyond 20 ppm; all are foreign
  libraries' uploads (GNPS, RIKEN, MoNA), whose m/z axes are miscalibrated or whose precursors are written to two
  decimals. No miss is another adduct, two are M+1 isotope peaks taken as the precursor, and re-reading the precursor
  from the MS2 peak list does not repair them. A precision-aware tolerance (half of the label's last decimal, the
  precision read per molecule because a float keeps no trailing zeros) recovers the rounded labels at no cost to
  four-decimal data and was adopted; widening to 15 or 20 ppm would cost 50 or 100 %
  more rows for recall only on populations the hidden test does not contain. The six charged tier-2 answers are
  library bookkeeping (a proton added to a cation's formula), and the four exotic-element ones are three synthetic
  drugs and arsenobetaine; As and Se would add 4 to 31 % of formulas, B and Si would double the table.
- **"Rank, never filter" was not implementable at high mass**, and the decision to keep only the physical rules makes
  it moot: under those rules a ±10 ppm window at 1,100 Da holds about 4 million formulas, and tier 1's dev table is
  15.8 million rows, 77 % of them from its five molecules above 900 Da. That is affordable (4 s on 32 processes; tier
  2's 156 million rows take 19 s) and is the table the filter work will start from.

Steps 1 to 3 of the implementation plan below are done; step 4 (a prior) is dropped by the decisions; step 5 is next.

## The decision: enumerate per query; do not materialise a formula pool

Both shapes were measured. "Generous bounds" are the per-mass-band COCONUT q99.99 limits of the
[research report](../../legacy-pipeline/reports/Candidate%20molecule%20pool%20generation.md); the query masses are the 188 test-like
tier-1 molecules (`np` and `tb` slices with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` excluded; 164.047–1,108.603 Da,
median 338.562).

| shape | all ten elements | CHNOPS only |
|---|---|---|
| per query, ±3 ppm: formulas per window | median 17, p90 562, max 44,732 | — |
| per query, ±5 ppm | median **28**, p90 932, max 74,610 | median 8, p90 85, max 844 |
| per query, ±10 ppm | median 60.5, p90 1,876, max 149,298 | median 15, p90 165, max 1,691 |
| per query, wall time for all 188 masses, one thread | **8.5 s** (45 ms per query) | 0.15 s |
| materialised pool, every formula in 157–1,159 Da | **2,227,809,719** | **23,044,093** |
| the same by band (157–300 / 300–500 / 500–800 / 800–1,159 Da) | 375,962 / 6,793,339 / 192,438,403 / 2,028,202,015 | 56,480 / 391,686 / 3,590,876 / 19,005,051 |

**Enumerate per query.** It is complete including halogens, it costs nine seconds for a whole test set, and it
spends nothing on masses no query has. A complete materialised pool over all ten elements is 2.2 billion formulas,
which is not worth holding; restricted to CHNOPS it is 23.0 million (about 140 MB packed as six small integers),
which is affordable but complete only for CHNOPS and still six times the 3,720,166 distinct formulas the current
candidate pool contains. If a materialised formula table is ever wanted for another purpose, the 23 M CHNOPS set is
the version to build, with per-query enumeration still covering the halogenated remainder.

## The algorithm

Nested iteration over heavy-atom counts with mass pruning, then hydrogen solved from the residual mass:

1. Loop over I, Br, Cl, F, S, P, O, N, C, breaking each loop as soon as the partial mass exceeds the window's upper
   bound. Loop limits are the per-element maxima over all mass bands.
2. For each heavy-atom combination, the hydrogen count is determined, not searched: `H` must satisfy
   `LO − m_heavy ≤ H · m_H < HI − m_heavy`, which in a ±5 ppm window admits zero or one value.
3. Accept a formula when it satisfies the element caps, the ratio caps, an even-electron parity check
   (`H + X + N + P` even, where `X = F + Cl + Br + I`; for this element set this is equivalent to the nitrogen rule)
   and an integer ring-and-double-bond equivalent `RDBE = C − (H + X)/2 + (N + P)/2 + 1` within the band's range.

The published alternative is Böcker and Lipták's round robin with an extended residue table, which is 56–150 times
faster than a naive search tree ([Dührkop et al., WABI 2013](https://arxiv.org/abs/1307.7805)). At 45 ms per query
the naive form is already far inside budget, so the round robin is an optimisation we do not currently need.

Permissively licensed implementations, if we prefer a library to our own code: pyOpenMS `RealMassDecomposer`
(BSD-3), CDK `MolecularFormulaGenerator` (LGPL-2.1, needs a JVM), Rdisop (GPL-2, needs R), GenForm (LGPLv2).
**Not eligible:** msbuddy, whose ranker is NIST20-trained and whose formula lookup unpickles joblib files, which
[POLICY.md](../../legacy-pipeline/POLICY.md#data) forbids; and SIRIUS, which the host bans outright
([thread 751373](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/751373))
and whose command line gates on a login in any case.

## Bounds policy: enumerate permissively, rank rather than filter

*Superseded by the decisions above: the stage applies the physical rules only and neither ranks nor filters.*

The generous bounds were derived to control **candidate crowding**, which is a cost paid downstream when isomers are
generated and scored. Formula enumeration has no crowding cost, so applying those bounds here discards real
chemistry for no benefit. Their measured cost on populations we care about: they remove 0.532 % of the test-like
set P1 (one real molecule, on the N/C cap), 0.169 % of the absent cohort and 0.442 % of the post-2024 temporal panel
([report](../../legacy-pipeline/reports/Candidate%20molecule%20pool%20generation.md), bounds section).

**Therefore: enumerate under valence-only rules (even-electron parity, RDBE ≥ 0, element caps implied by the mass
ceiling) and treat the per-band bounds as a ranking prior, not a filter.** At 348 Da that is 158 formulas instead of
26 — six times more, at no recall risk, and the isomer stage decides where to spend its budget.

The same reasoning rejects the Seven Golden Rules as a hard filter: their element set excludes iodine, which costs a
diiodothyronine in the test-like set, and their `P/C ≤ 0.3` rejects small phosphorylated metabolites
([Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/); retention measured in the report).
ZODIAC's authors make the general point: "using heuristic filters to exclude 'exotic' molecular formulas will in
practice often exclude valid molecular formulas."

## What actually decides completeness

**1. Where the window is centred — the dominant risk, and not a chemistry problem.** The neutral mass is derived
from the precursor m/z and an adduct assignment. A wrong adduct puts the window in the wrong place and the true
formula is absent at any width under any bounds. Our mass model is verified to a median error of at most 2.49 ppm
per adduct on train ([README.md](../../README.md), "Adducts"), and the test's ten adducts are all covered. Each test
molecule carries 1–16 spectra (median 3), so there are several independent mass estimates per molecule.
**Enumerate per spectrum per plausible adduct and take the union of the windows; do not commit to a single adduct
call before enumerating.** *Amended by the decisions above: the labels are trusted as given, since on tier 1 no
far-off spectrum is explained by another test adduct; the union over a molecule's spectra stands.*

**2. Window width.** The enveda timsTOF rows read +1.72 ppm median, calibrating to +0.06 ppm (−1.5 to +1.4 ppm at
the 5th and 95th percentiles; `legacy-pipeline/results/rankers/window/README.md`). A ±10 ppm window from the calibrated mass costs a
median of 60.5 formulas against 28 at ±5 ppm and still runs in seconds, so **use ±10 ppm**. The hidden test's own
error distribution is unverified, because the public `test.parquet` is a placeholder built from training rows
([other_data.md](../../other_data.md) section 3) — a further argument for the wider window.

**3. Element set.** `C, H, N, O, P, S, F, Cl, Br, I` omits 0.113 % of the absent cohort and 0.110 % of the temporal
panel — four arsenic phytochelatins and a silyl ether — and arsenic appears in 4.4 % of the molecules whose formula
the pool lacks entirely. Adding As, Se, Si and B costs little at this stage and a great deal at the isomer stage, so
the element set is a per-stage decision rather than a global one. F and I must stay in.

## Ranking the enumerated formulas

*Not pursued: the decisions above leave the stage without a prior or spectrum evidence; this section stays as the
survey of what could be used later.*

Because the policy was to rank rather than filter, the stage needed a prior. Three are eligible and need no spectrum:

- **MIST-CF's FastFilter** (MIT code, a formula-only network, 99 % recall within its top 256 candidates).
- **A refit of SIRIUS's published root priors**: hetero-minus-oxygen-to-carbon Pareto with α = 3.1453, a corrected
  RDBE normal with μ = 0.1482 and σ = 0.0734, ×0.25 per special element, ×0.05 when P exceeds (O+S)/2
  ([J Cheminform 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/)). The parameters are published; the fit
  would be ours, on permitted corpora.
- **FIDDLE v2.3.0's timsTOF checkpoint**, whose release script trains only on the Kaggle train file with
  `enveda-np-examples` held out. Eligible in principle, with no published accuracy, and **its compound split must be
  intersected against our dev and final-slice molecules before any dev reading**, or it leaks.

Two signals the current pipeline does not use at all, both of which narrow the formula set using the spectrum rather
than a prior:

- **MS/MS subformula explanation**, which cuts the candidate space 8–21-fold (BUDDY).
- **The M+1 isotope peak**, retained in 39–47 % of our timsTOF MS2 spectra at a median 0.91 times natural abundance
  — a weak but free constraint on the carbon count.

## What this stage does not do

Formula enumeration helps **reach**, never ranking. This was measured directly: a perfect formula oracle would
recover only 4 of the 48 CASMI would-be-B answers that fall below rank 300, because a median 99.6 % of the window rows
ranked above each of those answers already carry the answer's own formula (tier 2: 99.4 %), and the formula columns
were then tested as a re-ranker input and not adopted, at an expected board delta of −0.0016 [−0.0065, +0.0028]
(`legacy-pipeline/results/rankers/formula/README.md`). No formula-level prior, bound or enumerator can improve the ordering of a list.

Its value is therefore bounded by how often a formula is genuinely missing: 1.6 % of the absent cohort and 3.6 % of
the post-2024 temporal panel have a formula no other pool molecule carries. Those 91 molecules are 67.0 %
phosphorus-bearing, 29.7 % sulfur-bearing, 14.3 % halogenated, 4.4 % arsenic-bearing and only 5.5 % CHNO-only, with a
median mass of 568 Da. If a narrow new-formula channel is ever preferred to blanket enumeration, that is its shape.

This stage is necessary for the architecture and cheap enough that there is no reason to compromise its
completeness. It is not, by itself, a source of score.

## Implementation steps

1. ~~**Promote the enumerator** into the repository with tests.~~ Done: the C counter `pipeline/formula/enum.c` with
   `pipeline/tests/test_formula_enum.py`, then the numba enumerator `pipeline/formula/decompose.py` under the physical rules alone,
   checked against an independent brute-force search and the committed research counts (`pipeline/tests/test_formula_stage.py`).
2. ~~**Wire the mass stage.**~~ Done: `pipeline/formula/stage.py`, the neutral mass per spectrum from the label as given,
   the union of ±10 ppm windows, the table.
3. ~~**Measure recall directly.**~~ Done for tier 1 and tier 2: `pipeline/formula/recall.py`,
   [pipeline/results/formula](../results/formula/README.md); every miss is attributed to the window or to a rule,
   none to the enumerator. The absent cohort and the temporal panel are future work.
4. ~~**Add the ranking prior.**~~ Dropped by the decisions: no prior in this stage.
5. Size the isomer stage, which is where the cost is, starting from the tables this stage writes.

## Open questions

- ~~Whether to carry As, Se, Si and B~~: off in this stage, switchable (`--elements`); the isomer stage decides for itself.
- ~~Union or consensus over a molecule's spectra~~: the union; the table records how many spectra hold each formula.
- Whether FIDDLE's timsTOF checkpoint survives the leak check against our dev and final-slice molecules (only if a
  prior is ever wanted).
- ~~Whether MS/MS subformula explanation belongs in a later filter on this table or in the isomer stage~~: measured
  with the existing scorer on the dev tables ([results](../results/formula_rank/scorer_rank.md)). Below 700 Da its
  `llr` orders the enumerated formulas well (the answer first for 62 % of the test-like tier-1 molecules, within 10
  for 79 %, against 6 % and 44 % by mass alone; on tier 2, whose libraries mostly recorded the computed precursor
  m/z, mass alone puts the answer first for 45 % and `llr` for 39 %), but a cut that keeps 99 % of answers keeps
  95–97 % of the table, so it is an order for spending the isomer budget, not a filter. Above 700 Da the committed
  scorer's chance model saturates and it does not work. The peak-decomposition scorer written in answer
  (`pipeline/formula_rank/score.py`: the chance term per peak and never clipped, the deviation of each match scored, the
  peaks decomposed instead of the subformula space enumerated) puts the answer first for 80 % of the test-like
  molecules and within 10 for 95 %, 58 % and 81 % on tier 2, recovers the bands above 700 Da (all five tier-1
  answers above 900 Da first in tables of millions) at a fifth of the cost, and there a cut keeping 99 % of answers
  removes 45–85 % of the median molecule's table. Below 700 Da it remains an order, not a filter.
- Which filters on the enumerated formulas the test and validation sets support: the next piece of work on this stage.

## Evidence and provenance

The stage's own evidence is [pipeline/results/formula](../results/formula/README.md): the recall readings
(`recall_t1.json`, `recall_t2.json`, one row per molecule in the CSVs) and the stage records. The per-query and
materialised-pool counts in this note were measured on the remote box on 9 November 2026 with the reference counter
[`pipeline/formula/enum.c`](../formula/enum.c) (84 lines of C; the package [README](../formula/README.md)
records every count), reproduced by `pipeline/tests/test_formula_enum.py`. Nothing in `pipeline/formula/` is wired into serving:
predictions are unchanged. It was validated against the independently written enumerator behind the research report: 26 formulas
against its 26 at 348.1842 Da ±5 ppm, 138,582 against its 138,710 at 1,099.694 Da, and 327 against its 332 for
CHNOPS at the same mass — the differences are floating-point tolerance on the ratio caps.

Everything else cites: the [research report](../../legacy-pipeline/reports/Candidate%20molecule%20pool%20generation.md) and its notes under
`legacy-pipeline/research_notes/Candidate molecule pool generation/` (with the 43 measurement scripts and the output tables they produced), `legacy-pipeline/results/pool/README.md`,
`legacy-pipeline/results/rankers/formula/README.md`, `legacy-pipeline/results/rankers/window/README.md`, [README.md](../../legacy-pipeline/README.md) and
[other_data.md](../../other_data.md) section 3.
