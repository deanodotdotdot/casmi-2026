# c3-absent, experiment 2: the class-3 channel read on the naturally-absent cohort's dev part

Code: `benchmark/class3_absent/read.py` (the read per panel) and `benchmark/class3_absent/report.py` (the readings);
per-molecule outputs in `build/class3_absent/read_<panel>.parquet` (private), the readings in `readings.json`.

## Pre-registration (committed before any panel below is read)

**The cohort** is experiment 1's frozen `cohort.json` (sha256 in `../exp1/cohort.sha256`, checked by `read.py` before
reading). Only its dev part is read; the confirmation part is never read in this session.

**The view (the cohort's class-3 condition).** Every library row whose metric key or InChIKey first block is a cohort
molecule's key or block (dev and confirmation, all at once, as the benchmark's class-3 condition hides a whole tier) is
hidden; so is every row with the same peak list as a hidden row under any other key (`benchmark/peak_hash.py`'s hash).
The cohort's library-only pool rows are forbidden as candidates (they are the answers). Everything else stays visible.

**The method, unchanged.** Per dev molecule, its frozen query spectra (the library's own cleaned rows, never cleaned
again): the analogue search the served path runs (`AnalogueScorer.find`, as `rankers/class3/dump.py` calls it) in the
visible library; the generator on the first 20 relatives (SMILES from the ranker's tier-A pool cache, as served), pairs
on, 300 candidates; the channel's 34 features with the final30 ranker (torch 4 threads, as `rankers/class3/table.py`);
P by `predict/class3/channel_c3.json` unchanged; **the registered rule: slots 2, 5 and 10, P >= 0.02, no library
gate** (`predict.class3.channel.select`, with the pool's rows at the candidates' masses and the cohort's keys
forbidden); the answer's reciprocal rank at its position after `predict.merge.channel_insert` into a base list as long as
the pool's 10 ppm window (capped at 25), or 0. Nothing is tuned.

**What is read** (`report.py`):
- reach (the answer among the generated candidates, `rankers.class3.oracle.is_answer`), rank given reach (the answer's
  rank by P among the candidates; how many are put in) and the channel's class-3 MRR, each with a 95 % interval from 1,000
  bootstrap resamples of scaffold blocks (seed 0);
- by stratum: the headline (all instruments: the timsTOF stratum holds fewer than 100 dev molecules, `../exp1/
  cohort_manifest.json`), timsTOF and other, source (`gnps ingest only`, labelled "provenance unauditable", and `other
  sources`), chemistry class, and exposure (exposure-free: tier-1 molecules or outside the ranker's training split;
  exposure-affected: in the ranker's training split). **Every MRR is exposure-affected except the exposure-free
  stratum's**: the channel reads the contrastive ranker's score, and the ranker probably trained on these molecules;
- the same readings with the ranker-derived features (`rk_score`, `rk_rank`, `rk_z`, `rk_gap`) set to NaN
  (information, not a candidate);
- **comparison panels**, same code and settings, each under its own view (the panel hidden all at once), each split by the
  same scaffold rule and only its dev part read:
  - `multiplex`: the universe's multiplex products (fail C6) that pass C1-C5, C7 and C8 (what the would-be-3 proxy measures);
  - `multiplexlike`: the molecules removed by C6b only;
- the tier-C coverage of the cohort (0 by C6) and of the comparison panels (the multiplex structures in the test's
  range, by metric key or block, as the benchmark's tier-C table plus its library-only twins);
- **a pipeline check**: the same code on tier 1's dev would-be-3 molecules under the tier-1 class-3 condition
  (`benchmark.conditions`, tier-1 queries): it passes if the answer is generated and put in for within 2 molecules of
  `results/rankers/class3/read_c3.json`'s 15 and 11. If it fails, every reading below is reported with that caveat.

**What counts as "the cohort reads differently from the multiplex proxy".** The proxy is tier 1's would-be-3 reading in
`read_c3.json`: MRR +0.0051 [+0.0025, +0.0084] over 1,010 molecules and reach 15 of 1,010 (1.5 %; Clopper-Pearson
[0.8 %, 2.4 %]). The cohort's headline **differs** if its MRR interval and the proxy's do not overlap, or its reach interval
and the proxy's do not overlap; the direction is reported. The same criterion is applied to the `other sources` stratum,
and the cohort minus the `multiplex` panel (same pipeline) is reported with a two-sample block bootstrap interval.

**Decisions this informs** (the manager's; the evidence is given):
- **The judge's naturally-absent panel.** The cohort is recommended to fill it only if (a) every cohort molecule passed
  the live PubChem check (the fallback sweep), (b) the `other sources` stratum, the only one with a naturally-absent
  claim, holds at least 100 dev molecules, and (c) that stratum reads differently from the proxy by the criterion above.
  Whatever the reading, it cannot be headline-eligible if it holds no timsTOF spectra (the test's instrument): then it is
  recommended, at most, as a non-headline diagnostic.
- **The representation-training exclusions.** Evidence: the share of cohort molecules in the ranker's training split,
  and the full-minus-neutralised MRR on the exposure-affected molecules against the exposure-free ones.
- **Consistency with the board.** The board says tier C gains nothing visible; a test-like panel must agree. The cohort's
  tier-C coverage is 0 by construction, so tier C cannot gain on it; this is reported, not tested.

No fallback is planned: one read per panel.

## The readings (`readings.json`, `exposure.json`; read after the pre-registration `0fbbf95` and the freeze `ade69ad`)

**Pipeline check: passes exactly.** On tier 1's dev would-be-3 molecules this code generates the answer for 15 of 1,010
and puts it in for 11 (10 at slot 2, 1 at slot 5), MRR 0.0051: `read_c3.json`'s 15, 11 and 0.0051 (`readings.json`,
`pipeline_check`).

**The cohort's dev part** (3,551 molecules, 1,999 scaffold blocks; the view hid 10,948 library rows plus 47 peak twins
under 27 other keys, `build/class3_absent/read_cohort.json`). MRR and reach with 95 % block-bootstrap intervals; the
neutralised MRR has the ranker-derived features set to NaN; "takes" is the share of molecules given any candidate.

| group | n | reach | MRR | MRR, ranker neutralised | takes | answer at slot 2 / 5 / 10 |
|---|---|---|---|---|---|---|
| **headline: all instruments** | 3,551 | **28.5 % [25.9, 31.6]** | **0.1077 [0.0947, 0.1209]** | 0.0752 [0.0645, 0.0839] | 59.4 % | 719 / 90 / 49 |
| timsTOF | 49 | 2.0 % [0, 8.2] | 0.0041 [0, 0.0163] | 0.0000 | 8.2 % | 0 / 1 / 0 |
| other instruments | 3,502 | 28.8 % [26.2, 32.2] | 0.1091 [0.0957, 0.1227] | 0.0762 [0.0647, 0.0849] | 60.1 % | 719 / 89 / 49 |
| gnps ingest only (provenance unauditable) | 2,999 | 28.5 % [25.8, 32.3] | 0.1149 [0.1004, 0.1302] | 0.0807 [0.0681, 0.0903] | 60.5 % | 649 / 81 / 38 |
| **other sources** | 552 | 28.3 % [24.6, 32.2] | **0.0687 [0.0525, 0.0897]** | 0.0451 [0.0314, 0.0615] | 53.4 % | 70 / 9 / 11 |
| N-acyl amino acid or amide conjugate | 416 | 42.5 % | 0.1464 [0.1222, 0.1861] | 0.0899 | 68.3 % | 112 / 18 / 13 |
| alkaloid N-heterocycle | 256 | 43.0 % | 0.1773 [0.0955, 0.2083] | 0.1242 | 70.3 % | 85 / 11 / 7 |
| lipid or fatty acyl | 1,061 | 35.0 % | 0.1162 [0.0996, 0.1283] | 0.0830 | 58.5 % | 230 / 31 / 21 |
| glycoside | 172 | 26.7 % | 0.1157 [0.0765, 0.1511] | 0.0750 | 59.3 % | 39 / 1 / 2 |
| bile acid or steroid | 141 | 19.2 % | 0.0901 [0.0396, 0.1400] | 0.0397 | 51.1 % | 25 / 1 / 0 |
| peptide | 196 | 18.4 % | 0.0862 [0.0611, 0.1434] | 0.0490 | 51.0 % | 33 / 2 / 0 |
| other | 1,309 | 18.6 % | 0.0789 [0.0532, 0.0918] | 0.0623 | 57.3 % | 195 / 26 / 6 |

**Exposure-affected** (in the ranker's training split, 3,458): 0.1087 [0.0957, 0.1215]. **Exposure-free** (93: the 49
tier-1 timsTOF molecules and 44 in the ranker's validation split): 0.0699 [0.0370, 0.0989]; the 44 validation molecules
alone 0.1432 [0.0781, 0.1909] (`exposure.json`).

**Rank given reach** (headline): of the 1,011 molecules whose answer is generated, P ranks it first for 688, within 3 for
871; 857 are put in (MRR given reach 0.378). One more molecule's answer is put in although `is_answer` misses it (a
tautomer: the scorer's metric key matches, the drawn block does not), so 858 answers are in the lists. In the `other
sources` stratum P ranks the answer first for only 55 of 156 (89 put in): lipid homologues and isomers compete.

**The comparison panels** (same code; each hides itself; dev parts by the same scaffold rule):

| panel | n | reach | MRR | timsTOF part (n, reach, MRR) | other part (n, reach, MRR) | tier-C coverage |
|---|---|---|---|---|---|---|
| excluded multiplex (fail C6) | 670 | 7.2 % [4.9, 9.8] | 0.0231 [0.0121, 0.0351] | 629, 3.2 %, 0.0072 [0.0024, 0.0130] | 41, 68.3 %, 0.2683 | 100 % |
| excluded multiplex-like (fail C6b) | 1,243 | 48.2 % [35.9, 61.4] | 0.1524 [0.1173, 0.1912] | 229, 6.6 %, 0.0153 [0.0061, 0.0288] | 1,014, 57.6 %, 0.1833 | 0 % |
| cohort dev | 3,551 | 28.5 % | 0.1077 | 49, 2.0 %, 0.0041 | 3,502, 28.8 %, 0.1091 | **0 %** |

The multiplex panel's dev part is 670 of its 737 molecules: one steroid scaffold block holds most of it and a block is
never split. Its tier-C coverage is 100 % by construction (the C6 key match), the cohort's 0 %.

## The verdicts (pre-registered criteria)

- **The cohort reads differently from the multiplex proxy: yes, and higher.** Headline MRR 0.1077 [0.0947, 0.1209]
  against the proxy's 0.0051 [0.0025, 0.0084]; reach 28.5 % [25.9, 31.6] against 1.5 % [0.8, 2.4]: neither pair of
  intervals overlaps. The same holds for `other sources` (0.0687 [0.0525, 0.0897]; reach 28.3 %). Against the excluded
  multiplex panel read by this code: cohort minus multiplex +0.0846 [+0.0667, +0.1023] in MRR, +21.3 points [+17.5,
  +25.7] in reach; `other sources` minus multiplex +0.0455 [+0.0231, +0.0688].
- **What separates the readings is the instrument and the program, not natural versus synthetic.** Every timsTOF group
  reads like the proxy (cohort 0.0041, multiplex 0.0072, multiplex-like 0.0153), and every non-timsTOF group reads like
  would-be A or higher (cohort 0.1091, multiplex 0.2683, multiplex-like 0.1833; would-be A 0.0943). The timsTOF molecules
  are the multiplex program's (the cohort's 49 are the proxy's non-multiplex-like remainder); the Orbitrap and QTOF ones are
  library-dense series (lipid species, amide, ester and amine conjugate libraries) whose homologues stay visible one edit
  away (experiment 1: `nn_lib` median 0.73). The proxy measures the first kind; this cohort mostly the second.
- **Consistency with the board.** The cohort's tier-C coverage is 0, so tier C cannot gain on it: consistent with the
  board's tier-C reading. The board has never seen the class-3 channel, so it says nothing about the cohort's +0.11.

## Recommendations (the manager's decisions; the evidence)

1. **The judge's naturally-absent panel.** By the pre-registered conditions: (a) every cohort molecule passed the live
   PubChem check (batched, 6 November 2026; 3 of 5,079 candidates removed), (b) the `other sources` stratum holds 552 dev
   molecules (at least 100), (c) it reads differently from the proxy. So **the `other sources` stratum (752 molecules,
   552 dev) can fill the naturally-absent panel as a non-headline diagnostic only**: it has no timsTOF spectrum. Do not
   enroll the `gnps ingest only` stratum as naturally absent: its sub-library cannot be audited and it is dominated by
   reverse-metabolomics and MassQL chemistry. Caveats a reader of that panel needs: about 65 % of the dev stratum is lipids
   (357 of 552, mostly spectraverse), whose closest library homologue is often a chain-length variant; P ranks the answer
   first for only a third of its reached molecules; and the readings are exposure-affected. It measures "a homologue or
   conjugate absent from the databases with relatives in the library", not "a new natural chemotype".
2. **What the judge's enrollment would need** (described, not made: `benchmark/competition/panels.py::enroll_existing`
   reads only tier-1 answers and metadata, requires every source row to be `train:<row>`, and refuses the
   `naturally-absent-independent` kind):
   - an adapter that enrolls from a frozen library-cohort selection (`cohort.json` with its sha256) instead of
     `tier1_answers.parquet` / `tier1_meta.parquet`: molecule id, structure, metric key and blocks from the selection; the
     raw rows from the frozen query observation keys through `combined.parquet`'s `source_id` (`train:<row>` for 5,049 of
     the 5,072 molecules) and, for the non-train sources (BOKU flavonoids, MassBank 2026.03, MoNA natural products,
     REFRAME, Tuebingen, Utrecht, ...), an explicit raw-record enrollment by each source's own record id in `data/<source>`;
   - the `naturally-absent-independent` kind allowed when the enrollment carries per-molecule absence evidence (the pool
     snapshot's sha256 and maximum CID, the block check, the live PubChem record with its date), provenance (ingest library
     and sub-library, or "unauditable"), exposure (ranker split, exclusion-list membership) and the scaffold block as the
     family for clustering; dev-only membership with the confirmation part excluded like the final slice;
   - the class-3 view hiding the whole selection at once, keyed by metric key and every InChIKey block (an alias map built
     from `cohort.json`'s `blocks`), plus peak twins.
3. **The representation-training exclusions.** About 97.5 % of the cohort is in the ranker's training split. The
   ranker-derived features contribute +0.0332 [+0.0286, +0.0393] to the MRR on those molecules but +0.0068 [-0.0129,
   +0.0406] on the 44 dev molecules of the ranker's own validation split, the same population unseen as positives
   (difference +0.0264 [-0.006, +0.049], `exposure.json`): consistent with exposure inflating about a third of the reading,
   though not resolved with 44 molecules. **If the cohort (or its `other sources` stratum) is to serve as a panel, add all
   5,072 metric keys and their blocks to `exclude_keys.txt`/`exclude_alias_keys.txt` before any retraining**; until then,
   read the neutralised MRR (0.0752 headline, 0.0451 `other sources`) beside the full one.

## Limits

- Every MRR except the exposure-free group's is exposure-affected (the channel's ranker features); the neutralised
  reading still uses a generator and analogue search over a library that held these molecules' homologues, which is the
  point of the panel, not a leak.
- The pool's served list is not rebuilt: its length is taken as the pool's distinct keys within 10 ppm of the molecule's
  mass, capped at 25 (`window_keys` in `build/class3_absent/read_*.parquet`; at least 19 for every cohort molecule, 12 in
  the comparison panels). Any length of 9 or more puts an inserted answer exactly at its slot, so the positions are exact.
- The confirmation part (1,521 molecules) is unread.
