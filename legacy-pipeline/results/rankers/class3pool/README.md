# class3pool: the GNPS multiplex synthesis libraries as a class-3 candidate pool (a probe)

Branch `class3-pool-probe`, from `main` at `952f01f` (4 November 2026). The question: would the GNPS multiplex synthesis
libraries (`other_data.md` 5.4), used as a pool of candidate structures, cover the molecules the pipeline cannot reach
today, the ones in no database (class 3)? A light probe: fetch, key, count. Nothing is built into the pool or the
served path. The scripts are `rankers/class3pool/`, the outputs `build/rankers/class3pool/`, the records this directory.

**In short** (written after the counts; every number names its file below).

- The FILTERED partitions hold 270,901 entries and **82,857 distinct structures in the test's mass range**.
  **72,256** of them (87 %) are not pool rows at all, and 73,460 are in neither PubChem nor COCONUT.
- **Coverage of the class-3 proxy: 690 of 1,010 (68.3 %)** by metric key, against the bar of 10 %. Elsewhere it
  is 0 of CASMI's 392 new molecules (0 of its 8 would-be 3, 0 of its 29 eMolecules), 93 of tier 2's 3,172 (2.9 %), and
  68 and 39 of the dev set's would-be A and B. Every one of those hits is already a pool row.
- **Crowding at the dev set's would-be-A and -B masses: a median of 1 extra row** (p90 10 and 10.9), against the bar of
  4 and 17. Tier C could enter at tier A's factor.
- **Verdict: both bars pass, but the caveat the bar named before counting is decisive.** All 690 covered proxy molecules
  have no reference spectrum besides their own queries, so the proxy is the multiplex program measured on timsTOF.
  Nothing outside the program is covered. The design below would earn a read, but the read's class-3 gain would be an
  upper bound, and only the board can say whether the hidden test contains the program's products.

## The bar (written and committed before anything was counted)

**What is counted.** Identity is the scorer's metric key (`benchmark.scorer.key_and_composition`: stereochemistry removed,
RDKit canonical tautomer, InChIKey first block). The class-3 proxy is tier 1's 1,010 would-be-3 molecules (gnps slice,
in neither PubChem nor COCONUT; `results/rankers/review_counts.json`, `tier1_composition.all.would_be`), all of them in
the dev set. Tier-1 would-be A and B are counted over the dev set only (the final slice, `benchmark/frozen/final_slice_t1.txt`,
is not read). Mass windows are 5 ppm around the answer's exact mass, as in `results/pool/coverage.json`.

**The coverage bar: 10 % of the proxy, 101 of the 1,010 answers, by metric key.** Why:

- What a tier-C pool would add to the board is about p3 x c x m - cost, with p3 the class-3 share of the hidden test, c
  the share of class-3 answers the pool holds and m the MRR@25 of a held answer once it is in the window.
- p3 is about a third by the probes' arithmetic (`results/rankers/class3/README.md` on branch `rankers-class3`, 34d6dee;
  its board grid reads p3 at 0.1 to 0.37).
- m is taken as 0.3, deliberately below what the ranker reads on tier-B answers behind the 0.6 prior (class 2 would-be B
  0.7607, regrouped 0.6148 and 0.5897, `results/rankers/class3/read_c3.json` on `rankers-class3`). A multiplex answer
  would sit among its own combinatorial isomers, and the ranker has never been trained on such rows.
- For the gain to reach +0.01 on the board (the tier-1 spread to beat is 0.011, `docs/merges/merge_experiments.md`; the class-3
  channel was adopted at +0.0084, `read_c3.json`), c must be at least 0.01 / (0.33 x 0.3), which is 10 %.
- That is nearly seven times what the class-3 channel generates on the proxy (15 of 1,010, 1.5 %,
  `results/rankers/class3/yields.json` on `rankers-class3`). It is also more than twice that generator's ceiling with
  perfect retrieval (44 of 1,010, `oracle_t1.json` on `rankers-class3`).

**The bar is necessary, not sufficient.** The class-3 README already describes the proxy's answers as the bile-acid
esters and amides of the multiplex synthesis libraries. The timsTOF counterpart of the multiplex libraries
(GNPS-ION-MOBILITY-LIBRARY) is in train (`other_data.md` 5.4). So the proxy and the pool may share an origin, and a
high coverage could measure that shared origin rather than the hidden test. Passing the bar earns a design and a
benchmark read; only a board submission can say whether the test's class 3 looks like the proxy, which is the same open
question as the class-3 channel's. No independent class-3 set exists in the test's range: CASMI 2022's 8 would-be-3
molecules are 4 eMolecules synthetics below 157 Da, 3 AnalytiCon glycosides above 1,159 Da and one C11H16O5
(`results/benchmark/casmi2022/README.md`).

**The crowding bar: 4 extra rows per window at the median and 17 at the 90th percentile.** The extra rows are
multiplex structures in the test's range that are not already a pool row (by metric key or InChIKey first block),
counted within 5 ppm of the dev set's would-be-A and would-be-B answers. Up to that bar, tier C can enter the window at
tier A's factor (1.0). Above it, tier C needs its own prior factor, tuned as tier B's g was (0.6;
`results/merge/tierb/README.md`). Why:

- The bar is a tenth of tier A's own window at the tier-1 masses (median 38.5, p90 168; `results/pool/coverage.json`).
- If the extra rows are as hard for the ranker as tier-A decoys, adding a fraction f of rows scales the expected number
  of decoys that outrank the answer by (1 + f). The ranker's 0.86 on would-be A in class 2 (`read_c3.json`) means a
  little under 0.3 outranking decoys on average (MRR about 1 - lambda/2). At f = 0.1 that costs about 0.015, at the
  scale of the spread to beat.
- Tier B, at 50 times tier A's window (median 1,908.5), cost the plain ranker 0.37 on would-be A, and the 0.6 factor
  cut that cost to 0.002 (`results/merge/tierb/README.md`).

The crowding at the proxy's masses (the multiplex structures within 5 ppm of each proxy answer, the answer itself
included) is reported beside these bars. It is not judged against them: it says how many isomers a covered answer
would compete with, which is what m depends on.

## The fetch

`scripts/download_raw.py --only gnps_multiplex` (aria2c, 4 November 2026; `logs/download_filtered.log`) fetched
`MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{1..4}.mgf` (547 MB) and the GNPS2 API's library listing into
`data/gnps_multiplex/` (`SOURCE.md` has the sizes and sha256).

- **No provider checksum exists.** There is no `.md5` file and no `Content-MD5` header, and the ETag encodes mtime,
  size and inode. The files were regenerated the day they were fetched (`Last-Modified` 4 November 2026). aria2c
  checked each size against `Content-Length`, and the parsed counts were checked against the API.
- **The counts** (`counts_filtered.json`, `parse`): 270,901 entries, one per distinct `SPECTRUMID`. Partitions 1, 3 and
  4 match the API's `spectra_count` exactly. Partition 2 has 84,792 entries against the API's 84,782, whose listing
  dates from its July 2026 import.
- **Every entry carries a SMILES and an InChI**, and all are positive mode. 66,885 entries (24.7 %) are unambiguous
  (`known isomers: 0` in the name); the rest annotate a spectrum with one of N+1 isomeric structures.
- **The `-ALL-PARTITION-{1..6}` set (492,331 spectra) was not fetched.** The brief fetches it only if the FILTERED set
  covers little, and it covers 68.3 % of the proxy. The 320 uncovered proxy molecules have the same chemistry
  (below), so ALL may hold some of them. It is the natural second candidate if tier C is built: more coverage on the
  proxy and more crowding.

## The structures (`counts_filtered.json`, `key` and `count`)

`rankers/class3pool/probe.py` parses with `clean.readers.iter_mgf` and `mgf_fields`. It keys every distinct SMILES with
`benchmark.scorer.key_and_composition` (8 processes, without touching the shared key cache) and reads pool membership
from `build/pool/pool.parquet` by metric key, else by InChIKey first block (PubChem's rows carry the block).

| step | count |
|---|---|
| entries | 270,901 |
| distinct SMILES | 98,270 (all parsed, all keyed) |
| distinct structures (metric keys) | 83,049 (2,412 charged) |
| in the test's range, 157 to 1,159 Da | **82,857** |
| ... already pool rows, tier A | 3,995: COCONUT 982, PubChem biology-linked 1,201, library only 1,812 |
| ... already pool rows, tier B | 6,606 |
| ... **new (no pool row)** | **72,256** |
| ... in neither PubChem nor COCONUT | 73,460 (the 72,256 new and 1,204 library-only rows) |

94 structures match a pool row by InChIKey block only, and 157 match a pool row at another mass (another charge state).

## Coverage by metric key (`counts_filtered.json`, `coverage`)

| set | molecules | covered | share |
|---|---|---|---|
| **tier 1 dev, would-be 3 (the class-3 proxy)** | 1,010 | **690** | **68.3 %** |
| tier 1 dev, would-be A | 894 | 68 | 7.6 % |
| tier 1 dev, would-be B | 242 | 39 | 16.1 % |
| tier 1 dev, all | 2,146 | 797 | 37.1 % |
| tier 2 | 3,172 | 93 | 2.9 % |
| CASMI 2022 new | 392 | 0 | 0 |
| CASMI 2022 new, would-be 3 | 8 | 0 | 0 |
| CASMI 2022 new, would-be A / B | 202 / 182 | 0 / 0 | 0 |
| CASMI 2022 new, eMolecules / AnalytiCon | 29 / 363 | 0 / 0 | 0 |

Every covered benchmark molecule is a library molecule, so it is already a pool row: none is covered by a new row.
Tier 1's dev set is read without the final slice.

**What the covered proxy is** (`proxy_chemistry`; per molecule in `proxy_coverage_filtered.csv`). Each molecule
takes one family, the first that matches among steroid conjugates, acyl carnitines, N-acyl amino acids, other
amides, fatty-acid esters and other esters (`probe.py`, `SMARTS` and `families`). The counts, of 690:

- **steroid (bile-acid) esters 480**;
- other esters 64;
- steroid amides of a non-amino-acid amine 51;
- fatty-acid esters 28;
- N-acyl amines 30 (18 with another acyl, 12 with a fatty acyl);
- N-acyl amino acids 6;
- other steroids 6;
- other 25.

By pattern: steroid core 537, acyclic ester 575, aryl or enol ester 98, secondary amide 87, fatty chain 97, phenol 82,
primary amine 51, indole 12. None is a glycine, taurine or carnitine conjugate, since those are known and in PubChem.
The 320 uncovered proxy molecules are the same mixture: steroid esters 185, other esters 44, N-acyl amines 33,
fatty-acid esters 18, steroid amides 12.

The 82,857 multiplex structures in range spread more widely. N-acyl amines lead (14,987 with another acyl, 3,100
with a fatty acyl), then other esters 14,335, steroid esters 12,825, steroid amides of amino acids 8,706, N-acyl amino
acids (7,729 and 2,824), steroid amides of other amines 7,716, fatty-acid esters 6,277, acyl carnitines 131 and other
3,586.

**Provenance.** All 690 covered proxy molecules are in tier 1's refs bucket 0: no reference spectrum besides their own
queries (`proxy_chemistry.covered.refs_bucket`). For 333 of them at least one multiplex entry is unambiguous
(`known isomers: 0`).

## Crowding of a 5 ppm window (`counts_filtered.json`, `crowding`, `random_order_covered_proxy`)

All counts are around each answer's exact mass. The tier-A and A+B columns are the pool's own windows at the same
masses; the pool's README reads 38.5 and 1,908.5 at the median over all tier-1 masses (`results/pool/coverage.json`).

| set | multiplex in range | in neither PubChem nor COCONUT (tier C for the read) | **new rows (what serving adds)** | tier A | tier A + B |
|---|---|---|---|---|---|
| would-be 3 (proxy), 1,010 | 10 / 43 | 10 / 41 | 7 / 34 | 30 / 109.3 | 632 / 4,727 |
| would-be 3, covered, 690 | 13.5 / 46 | 13 / 43 | | | |
| **would-be A, 894** | 1 / 13 | 1 / 11 | **1 / 10** | 53 / 182.7 | 3,078.5 / 10,606.5 |
| **would-be B, 242** | 2 / 14 | 1 / 12.8 | **1 / 10.9** | 31.5 / 122.8 | 3,023 / 7,239.8 |

Each cell is median / p90. At would-be A and B, 46.5 % and 37.6 % of the windows gain no row at all.

A covered proxy answer competes with a median of 13 tier-C structures, itself included: positional and partner
isomers of one conjugate. Random order would score 0.331 within the tier-C rows alone. With tier A's rows added (a
median window of 48), random order scores 0.121. The ranker has to beat these floors on rows it has never been
trained on.

## The verdict against the bar

- **Coverage: passes.** 690 of 1,010 (68.3 %) against the bar of 101 (10 %).
- **Crowding: passes.** At the would-be-A and -B answers' masses tier C adds a median of 1 row and a p90 of 10 and 10.9,
  against the bar of 4 and 17. It can enter at tier A's factor (1.0); no prior of its own is needed to start.
- **The pre-registered caveat decides what the pass means.** The bar called proxy coverage necessary, not sufficient,
  because the proxy may share the libraries' origin. The counts say it does:
  - every covered proxy molecule has no other reference spectrum;
  - the families are the program's own (bile-acid esters and amides with non-standard partners);
  - nothing outside the program is covered: 0 of CASMI's 392 new molecules, and none of tier 2's or the dev set's
    would-be A and B by a new row.
- So a benchmark read of tier C on the proxy would measure how much of the program's chemistry the program's own
  list holds. That is an upper bound for the hidden test.
- If the test's class 3 resembled the proxy, the board would gain about p3 x c x m = 0.33 x 0.683 x m: +0.027 to
  +0.075 for m between the random-order floors 0.121 and 0.331. If the test holds no multiplex products, it gains
  nothing and pays only the crowding, a median of 1 extra row at the would-be-A and -B masses.
- **Recommendation: build tier C only together with a board check.** The read below measures the cost on classes 1
  and 2 and CASMI, which is real. The would-be-3 gain is not evidence about the test.

## Design of a tier-C pool (not built)

**Rows.**
- **Serving:** the 72,256 new structures in range, one per metric key, with columns `molecule_key` (the metric key),
  `smiles` (the first entry's SMILES, as served), `exact_mass` (RDKit, from the SMILES), `tier` = "C", every biology flag
  False, `cid` -1, and `pmid_count`, `patent_count` and `n_taxa` 0.
- **Benchmark:** the 73,460 structures in neither PubChem nor COCONUT. These are the serving rows plus the 1,204
  library-only multiplex molecules. The class-3 condition hides the library rows, so their tier-C twins must exist
  for the read.
- Outside class 3 the 1,204 duplicate tier-A rows and are dropped by key (tier A wins). Both definitions therefore serve
  the same lists under classes 1 and 2.
- The table is kept separate from `pool.parquet` (sorted by mass, 93 million rows) and read whole: 1.86 MB of zstd
  parquet for the serving rows (`tier_c_table`, measured in memory, never written).

**How rows enter the window.**
- The merge's 5 ppm window over tiers A and B gains the tier-C rows at the query's mass, with the tier factor
  g_C = 1.0. The crowding bar is met, so no prior is needed to start. Tier B stays at 0.6.
- The ranker embeds tier-C structures on the fly exactly as it does tier B's (`ranker.structures.FingerprintSet.compute`,
  then the structure encoder). No embeddings are precomputed.
- In the re-ranker's features a tier-C row looks like an undocumented tier-A row: `tier_b` 0, `tier_factor` 1, the
  popularity and taxa features 0.
- Tier 2 holds no tier-C answer, so the re-ranker cannot learn a tier-C indicator without training on the proxy,
  which is the benchmark itself. The first read therefore uses the registered model unchanged.
- The popularity features favour documented rows (decoys have pop 0 at 0.77 to 0.85, answers at 0.23 to 0.48;
  `results/rankers/review_counts.json`, `label_shift_class2`), so the re-ranker may bury tier-C answers. That is one
  thing the read measures.
- The class-3 channel's slots (`results/rankers/class3/README.md` on `rankers-class3`) are independent and can sit
  on top.

**Kaggle cost.**
- **Dataset:** +1.9 MB.
- **Embedding:** only the window's tier-C rows, a mean of 3.9 to 12.5 per molecule at the dev masses (`crowding`,
  new rows). That is a few thousand rows for 400 molecules, about a second at kernel v4's tier-B rates (2,793,335 rows
  fingerprinted in 511 s and encoded in 490 s on 4 CPUs; `results/kaggle/README.md`).
- Precomputing all 72,256 embeddings instead would cost about 148 MB, at the 2,048 bytes per row of
  `pool_A_embeddings.npy` (2,336 MB for tier A's 1,140,414 rows), and about 26 s at the same rates. It is not needed.

**The first read**, one candidate:
- The registered recipe (`merge_rerank_combined3_regroup_top300_poolstruct`), with tier C added at g_C = 1.0, paired
  against the same recipe without it.
- The tier-1 tables are rebuilt with tier C in the windows (`benchmark/rerank_features.py`, the 12 to 25 GB job of
  `AGENTS.md`), over the dev set only.
- Readings:
  - **class 3** over the dev set, the answers and aliases hidden from tiers A and B and from the library as now, tier
    C visible, reported on would-be 3, A and B. The would-be-A and -B readings include 68 and 39 molecules that tier
    C itself holds;
  - **class 1** (refs >= 1), **class 2** would-be A and would-be B, and the regrouped would-be B (counts kept and
    resampled): the cost, from the extra rows;
  - **CASMI 2022's 392 new molecules** under the hidden condition, as information. None is covered, so it reads pure
    cost.
- The extended board as the class-3 channel reads it, 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped) + p3
  d(class 3), with the would-be-3-only term beside it.
- The rule, to be committed before the read: adopt only if the board at p3 0.3 and p2B 0.2 is above zero with its interval,
  every cost floor is at least -0.03, and CASMI's new-molecule cost is at least -0.01. Even when adopted, it is a
  board submission, not a final, because the would-be-3 term is an upper bound.
- If the read is made and tier C is kept, the ALL partitions are the second candidate.

## Jobs and files

- `.venv/bin/python -I rankers/class3pool/probe.py --set filtered` at `b8838d1` (`logs/run_filtered.log`): parse 4 s,
  key 226 s on 8 processes, count 16 s. The record is `counts_filtered.json` (`git_commit` b8838d1), the per-molecule
  file `proxy_coverage_filtered.csv`. The main process peaked at 3.1 GB resident (the filtered pool reads; the log's
  `maximum resident set size`).
- `build/rankers/class3pool/`: `entries_filtered.parquet` (one row per entry), `strings_filtered.parquet` (every SMILES
  keyed), `structures_filtered.parquet` and `structures_filtered_pool.parquet` (one row per metric key, with pool
  membership).
- `tests/test_class3pool.py` covers the families, the keying and the window count.
