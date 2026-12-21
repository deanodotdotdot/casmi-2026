# Enumerate and score: Steps 0, 1 and 2

Records of the experiment designed in [pipeline/docs/enumerate-and-score.md](../../docs/enumerate-and-score.md). It
generates new isomers around database structures before ranking: MIST predicts a fingerprint from the spectra, a beam
search applies two valence-preserving bond edits around the formula's best database structures, and a bounded number of
new structures enter the ranking under an explicit "generated" prior. The stage is built and off by default
(`pipeline/run.py --enumerate`).

The design's first three steps are run. Step 0 counts which evaluation molecules each model saw in training. Step 1
checks correctness and measures runtime on 24 molecules without reading any label. **No outcome is read in either
step.** Step 2, the pilot, was run on the user's decision of 16 November 2026 as research with no runtime limit, and
read once: **[pilot.md](pilot.md)**. With the answer hidden, the search at depth 1 puts the answer in the first 25 for
27 of 256 Public natural products (G = 0.015), and moves no answer with the ordinary database (H = 0); on the 73
molecules MIST never saw it puts none there, and the design's bar to continue is not met. A submission with the stage on
is prepared as a probe of the board on the user's instruction: **[submission.md](submission.md)** (the notebook, its
dry runs and the forecast written before it). Steps 3 and 4 (the full development reading and the one external
reading) are not run.

## Step 0: which evaluation molecules each model saw ([exposure.json](exposure.json))

Section 9.3 of the design asks for the exposure count before any search output is read. It reads identities and
training lists only. Each model has its own flag:

- **MIST** (`mist_msg_aug`) saw a molecule when one of its keys (every key of its identity group, and its accepted
  answers' metric keys and InChIKey first blocks) is a key of a structure of MassSpecGym's training or validation
  spectra, or of the 4M list behind the checkpoint's synthetic spectra; or when an answer's fingerprint equals the
  fingerprint of such a structure. This is the archive's rule (legacy: `results/rankers/mist/README.md`), with metric
  keys added for the 4M list.
- **The ranker** (`sim67`) saw a molecule when it was trained or validated on the measured spectra of one of its keys
  (`trained_on` of the standard page, or any key of its identity group among the cleaned table's molecules less the
  benchmark keys: the 268,979 molecules of sim67's record), or on a GLACIER simulation of it: the 815,245 structures of
  sim67's record, matched by competition key or plain InChIKey first block.
- **GLACIER** saw a molecule when it is in any split of MassSpecGym (`in_massspecgym_any_split`).

Every answer parses and no flag is null, so no molecule's exposure is unknown.

*Review, 15 November 2026:* the ranker's flag first read `trained_on` alone, which matches the answer's metric key only,
while MIST's read every key of the identity group. One Public natural products molecule of fold 0 was therefore counted
as unseen although the ranker trained on the spectra of a deuterated form that its identity group lists as an alias.
The ranker's flags now read every key as MIST's do, and the plain first blocks of its simulated structures count. The
rerun changed two molecules: the ranker saw 2 more of Public natural products, and 138 pooled molecules, not 139, are
unseen by all three models. `trained_on` is kept beside the new flag (`ranker_trained_on`; it still agrees with the
standard page for all 12,185 cases).

All folds, every molecule of each dataset's primary denominator (the counts on folds 0 to 4 are in the record):

| Dataset | Molecules | Seen by MIST | Seen by the ranker | Seen by GLACIER | Unseen by MIST | Unseen by the ranker | Unseen by GLACIER | Unseen by all three |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 156 | 0 | 157 | 15 | 171 | 14 | 9 |
| TIMS Bench plant standards | 17 | 16 | 0 | 16 | 1 | 17 | 1 | 1 |
| Public natural products | 3,332 | 2,501 | 2,468 | 2,230 | 831 | 864 | 1,102 | 138 |
| GNPS timsTOF stress | 8,033 | 4,150 | 5,687 | 2,047 | 3,883 | 2,346 | 5,986 | 1,346 |
| CASMI 2022 transfer | 468 | 131 | 264 | 63 | 337 | 204 | 405 | 176 |
| CASMI 2017 | 164 | 109 | 131 | 113 | 55 | 33 | 51 | 11 |

MIST's synthetic lineage matters: it adds molecules that its real training spectra do not hold (6 of Enveda natural
products, 399 of the pooled population below). The two CASMI sets are counted from identities only; no CASMI outcome is
read.

**The population the decision is read on.** Section 9.3 registered a minimum of 100 molecules. The natural-product
development population is the deduplicated combined population of Enveda natural products, TIMS Bench plant standards
and Public natural products in folds 0 to 4: 3,294 molecules. **138 of them are unseen by all three models** (9, 1 and
128 by primary dataset). That is at least 100. So, as registered, section 10.3's criteria will be read on these 138
molecules, and the loss H will be read and reported on both the 138 and the full 3,294. 138 molecules are still few: a
loss of 0.005 in MRR@25 may not be resolved on them, which is why the full population is read beside them.

`scripts/exposure.py` writes the record; its payload (one row per case) and caches are in
the worktree's `build/isomer_search/exposure/`. The first run took 27 minutes on 32 processes; the review's rerun read
its caches of the three structure lists' identities and took 31 seconds. Checks against the archive: the
same 194,119 training and 19,429 validation spectra and 28,432 SMILES; the same 3,922,527 SMILES in the 4M list; all
213,548 compact training and validation target fingerprints equal the fingerprints computed here from the label SMILES.
One limit: the 4M list's metric keys were computed only for its SMILES whose heavy-atom composition is that of an
accepted answer (1.9 million of 3.9 million). Tautomer canonicalization keeps the heavy atoms, so no other SMILES can
carry an answer's metric key; an alias of another composition (a salt record) is matched by first block and fingerprint
only.

```sh
/home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/exposure.py --evaluation /home/dean/mass-spec/build/evaluation \
    --mist-data data/mist_2026 --fourm data/massspecgym_4m/MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv \
    --out build/isomer_search/exposure --record pipeline/results/isomer_search/exposure.json
```

## Step 1: correctness and runtime, label-blind ([step1.json](step1.json))

**Outcome: every invariant holds, and the recipe is a cost failure.** None of the three registered settings (depth 3,
then depth 2, then depth 1, each at beam width 2) fits the target of two extra hours for a 400-query file on Kaggle's four
CPUs. Depth 1 projects to 2.7 hours. Section 11 says what follows: stop and report a cost failure; do not introduce
partial neighbourhoods. The pilot (Step 2) was not run on that rule; the user's decision of 16 November 2026 ran it as
research with no runtime limit ([pilot.md](pilot.md)).

**The panel.** 24 identity groups of Public natural products in folds 0 and 1, the first by the SHA-256 of
`[20261114, component_id]`. They run through the pipeline's chain from their three-spectrum queries. No label chose
them, and no place or recall of an answer was read. The answer-hidden view of these 24 hid 24 index entries (26 keys),
emptied 1 formula, and left no hidden key among any molecule's candidates.

**Invariants** (both conditions, ordinary and answer-hidden):

| Check | Result |
|---|---|
| The adapter with expansion disabled (cap 0) against the ranking stage | `ranked.parquet` and `molecules.parquet` equal, 2,400 rows |
| Molecules with no admitted candidate | 6 of 6: rows equal to the baseline's |
| Molecules with admitted candidates | 18 of 18: the known rows keep their order and features, and move by one offset |
| Every search finished | yes: 18 complete, 6 with no supported spectrum, none incomplete |
| Neighbourhoods against an independent enumeration | 12 of 12 sampled states equal (after the fix below) |
| The skeleton-key premise at every conversion | no failure |
| GLACIER's raised simulations | 0 of 360 generated structures, 0 known |
| The search's proposals with 16 workers and no ledger against 32 workers and a ledger, in two machine sessions | equal |

**A defect Step 1 found and that was fixed.** The first completeness check failed: in 2 of 4 sampled states, one
neighbour was written differently by the search and by the independent enumeration. RDKit perceives aromaticity in the
order it meets atoms and bonds, and for a few strained ring systems that order decides. A product is now read through
its canonical Kekulé SMILES, so its identity depends on the edited graph alone (operator version 2). The searches made
before the fix were set aside, and everything above was read on version 2. 1,607 of 1.93 million valid products (0.08%)
have no stable SMILES and are rejected.

**Coverage.** 18 of 24 molecules were searched, 51 formulas in all. The other 6 have no native [M+H]+ or [M+Na]+
spectrum, so MIST cannot read them. No selected formula lacked an eligible seed. The charge rule refused 2,578 database
structures as seeds, and 10 radicals were refused. Each of the 18 searched molecules had 20 candidates admitted (360);
27 of them reached the shortlist's threshold for GLACIER's term in the ordinary condition, 28 in the answer-hidden one.

**Runtime.** Measured in one machine session (`runtime_profile`): the ordinary condition's search at each setting, in
production's form (no ledger), one worker per physical core. A query's cost is its search worker's CPU time on one core.
The projection multiplies the mean by 400 queries and by Kaggle's measured slowdown for the ranking stage (1,279 s on
Kaggle's four CPUs against 410.6 s on four CPUs of this box: `pipeline/deploy/README.md`), over four CPUs. It adds
GLACIER's simulations of the qualified candidates at 132 ms each (the archive's Kaggle rate) and the proposals' ranker
cosines, measured as the slowdown's own baseline was: the adapter on four CPUs of this box with four torch threads and
four fingerprint processes (213 to 234 s for 400 queries).

*Review, 15 November 2026:* the adapters had first been measured on 16 threads and 16 processes, and that wall time was
multiplied by the four-CPU slowdown, which understated the proposals' cosines (166 to 177 s). They were measured again
in the same machine session, with the searches read rather than run again (`profile --reuse-searches`). The extra time
rose by 42 to 57 s per setting; the decision is unchanged.

| Setting | States expanded per query | CPU s per query (median / p90 / max) | Mean | Kaggle search, 400 queries | Kaggle extra in all | Target 7,200 s |
|---|---:|---|---:|---:|---:|---|
| depth 3, width 2 (the recipe) | 75 | 21 / 238 / 1,131 | 128 | 39,961 s | 40,233 s (11.2 h) | missed |
| depth 2, width 2 | 45 | 15 / 146 / 630 | 79 | 24,574 s | 24,911 s (6.9 h) | missed |
| depth 1 | 15 | 8 / 54 / 241 | 30 | 9,290 s | 9,766 s (2.7 h) | missed |

Means include the 6 queries with no supported spectrum, which cost nothing. MIST's inference costs 0.2 CPU seconds per
query. The cost lies in the large molecules. A query's states have on average 820 to 880 valid distinct neighbours at
the median query, about 4,000 at the 90th percentile and up to 7,600. The tail queries take most of the time. At depth 3, enumerating the
neighbourhoods takes 81% of the search's CPU time (1.4 ms per distinct neighbour), the identity conversions 18% and the
seeds 1%. Other measurements at depth 3:

- identity conversions per query: median 618, 90th percentile 1,016, at most 1,358; 0.04 s each on average
- scored neighbour rows per query: median 46,369, at most 563,411; `N_scored` (distinct new structures) median 28,610
- the ledger: 22.9 bytes per row with hashes only, 32.1 with the search SMILES. At depth 3 the answer-hidden runs on the
  3,520 molecules of the three natural-product datasets would hold about 340 million rows, about 11 GB. That fits the
  141 GB free.

**What this does and does not say.** The failure is the cost of this implementation, on this box, projected with a
slowdown measured on another workload (torch, not RDKit). Each distinct neighbour costs 1.1 to 1.4 ms of RDKit work in
Python: building the edited molecule, writing and parsing its SMILES twice, the fingerprint and the skeleton key. A faster implementation, or a
cheaper recipe, would be a new decision for the user; this record selects nothing. The 32-worker readings
(`runtime_run`) share each physical core between two workers and are kept as diagnostics only.

**Sessions.** The box rebooted twice during Step 1. The chain, the hidden view and the baseline rankings are from the
first session (they are deterministic and were reused). The ordinary condition's depth-3 search is from the second. The
answer-hidden search and the whole runtime profile are from the third, the profile's adapters measured again there on
four CPUs. `sessions` in the record gives the times and kernels. All the timings the decision rests on come from the third session. The first session wrote its outputs under
the main checkout's `build/`; they were moved, unchanged, to the worktree's `build/isomer_search/`.

```sh
/home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/step1.py run --reuse --record pipeline/results/isomer_search/step1.json
taskset -c 0-15 /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/step1.py profile \
    --record pipeline/results/isomer_search/step1.json --processes 16
```

## The skeleton-key premise ([premise.json](premise.json))

The search computes a structure's competition identity only where it decides something. It compares a cheaper key
first: the skeleton key, the heavy-atom graph with every bond single. This is sound only if RDKit's tautomer
canonicalization never changes which heavy atoms are bonded. It was tested before the search was written, on 110,000
real structures: 60,000 random entries of the isomer index, and 30,000 and 20,000 random candidates of the Public natural
products and GNPS timsTOF stress runs. **The skeleton key of the canonical tautomer equals the input's for all 110,000**
(RDKit 2026.03.3). The search also asserts the premise at every conversion it makes, and a single failure stops the run.
Standard InChI keeps every bond between the index's ten elements (it disconnects metals only), so two structures with
different skeleton keys have different competition identities.

`scripts/premise.py` writes the record:

```sh
/home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/premise.py --record pipeline/results/isomer_search/premise.json
```

## What was built

| Component | Path | What it does |
|---|---|---|
| MIST guide | `pipeline/mist/` | The archive's audited MIST inference, ported with its MIT notice. Native [M+H]+ and [M+Na]+ observations only, each predicted alone and averaged. The full Bernoulli log likelihood of a binary Morgan fingerprint. The checkpoint is read by SHA-256 with `weights_only` and strict loading. |
| Edits | `pipeline/isomer_search/edits.py` | The heavy-atom switch and the hydrogen switch on an explicit Kekulé state; section 5.2's validity checks; the search identity, the skeleton key and the competition identity. |
| Search | `pipeline/isomer_search/search.py` | Seeds by the guide (or by the random-seed control's hash), a beam per seed, proposal retention over every scored neighbour, identity conversions only where they decide. |
| Stage | `pipeline/isomer_search/stage.py` | Reads the isomer stage's output and the cleaned spectra; writes `isomer-search/v1` (proposals, provenance, molecules, an optional ledger, a record). |
| Ranking adapter | `pipeline/isomer_rank/generated.py` | The set `ranker-glacier`, unchanged, over the known and the admitted new candidates: admission (at most 20), the generated prior r / N_scored, GLACIER's term only from the shortlist's 100th; writes `ranked/v5`. |
| Answer-hidden view | `pipeline/evaluation/hidden_view.py` | Judge-side: each molecule's database view without its answer identities and aliases, with the counts, posterior and cut recomputed (`candidates/v1`). |
| Reader | `pipeline/evaluation/search_reader.py` | Judge-side: reach, retention, admission and place per molecule; the prior-offset curve; G, H, p0, pB with grouped bootstrap intervals; section 10.3's criteria. |
| Opt-in | `pipeline/run.py --enumerate` | Runs the stage and the adapter; without it, the run is the baseline's. |
| Tests | `pipeline/tests/test_isomer_search.py`, `test_mist.py` | Section 13's items 1 to 7 (the tests that need MIST's checkpoint skip without `MIST_CHECKPOINT`). |
