# Wave 15 MA-0B: leakage, chemistry controls and sampler

CPU-only Stage-0 diagnostic. **The raw packs fail the leakage audit.** No production options, ranking code, model weights,
GPU resources or external checks change. The three numerical reports are written
by the scripts in this directory; measurements are complete.

The leakage audit calls `collect_banned_keys(include_dev04=False)` and
`identity.load_protected()`, then adds all four permitted datasets' fold-0..4
truth aliases through predicate-filtered reads, including the cube is_answer
keys and structures used by the helper as historical fallback aliases. It compares each training
representation (source IK14, normalized RDKit IK14, competition tautomer key)
against the union of banned aliases. Every W13 molecule, including all CSR
negative molecules, and every T25 sidecar molecule is recomputed. Resumable
identity blocks are stored in this worktree's `build/w15_ma0b_hygiene/`.
`pipeline.evaluation.identity.normalize` is the repository's normalization
primitive used by `identity.resolve_one`; its `molecule_key` already performs
the competition's pinned RDKit tautomer canonicalization.

The correspondence control uses the in-database **Cond-A T07/T08/T27 noref,
no Reach** baseline. It does not estimate incremental or cumulative full-stack
ranking gain against `w14_full` or the submitted `0.492` pipeline. Wrong-molecule
nulls use the same eligible query cohort for observed and shuffled rates, with
100 independent, eligibility-constrained donor draws. Missing same-formula
partners remain visible. Null percentile intervals describe donor resampling,
not population uncertainty. Candidate differences use 10,000 molecule-paired
bootstrap replicates. Dehydrated views have reduced subformula bounds and no
complementary-cleavage feature. Both individual peaks must exceed the intensity
or m/z threshold in each stratified grid.

The sampler holds 16 distinct molecules per microbatch, with paired V draws in
8 real and 8 simulated groups. That makes every microbatch exactly 50:50 by
view count. T25 sodium replaces at most 10% of simulated views on molecules
shared with GLACIER. Most GLACIER molecules have two acquisitions; V>2 can use
explicitly counted replacement draws. These are not additional independent
measured spectra. Small negative slates retain their available same-formula
members and pad with a masked `-1`. The timing covers raw peak selection,
normalization and contiguous collation. It excludes graph/subformula preparation,
PG-01 augmentation, model execution and initial disk loading. The output marks
W13 simulations as needing PG-01 and T25 as already styled. PG-02 denotes
subformula-assignment dropout and never removes measured masses or intensities.

Reproduce from the repository root, with the shared INPUTS mounted read-only:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w15_ma0b_hygiene/audit_leakage.py --workers 5
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w15_ma0b_hygiene/baseline.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w15_ma0b_hygiene/run_correspondence.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w15_ma0b_hygiene/build_sampler_allowlist.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w15_ma0b_hygiene/benchmark_sampler.py
```

Run build_sampler_allowlist.py after the full identity audit. The raw packs fail; the benchmark requires the separate clean allowlist to pass. The two requested unit
suites, the repository fast suite and branch preflight are required before the
review handoff. This change owns this directory, the dedicated unit test and one appended
graveyard record for the failed proxy. `stage.py` and `config.py` each have zero changed lines.

The first e35-only reading at `970e27a5` and the subsequent coverage-only
correction are retained as `correspondence_first_e35_reading.json` and
`correspondence_coverage_only_reading.json`. Their original binary gates are
superseded: scarce coverage is not evidence against chemistry. Review #40/#43
identified non-isolated single-view signal and fixed-query null intervals.

Revised rule, declared before the next chemistry run: Control 2 on baseline
errors is primary. It must show positive true-minus-rival cross-view support
AND positive residual support beyond a factorized single-view baseline on the
same observed edges, for both unweighted and salience-weighted scores, in each
dataset (10,000 molecule-paired bootstrap, n>=10 complete pairs). The factorized
baseline asks only whether each observed endpoint is independently reproduced;
the cross-view score additionally requires a corresponding simulated edge.
Weighted support uses the maximum eligible simulated endpoint intensity product,
not a sum over multiple candidate peaks. Control-1 primary uncertainty uses
matched-peak fraction for shared-neutral/complementary relations; binary event
rates and intensity coverage remain separate descriptive results.
Per-polarity single-view peak coverage and all-eligible molecule results are
secondary. Control 1 is necessary molecule-specificity evidence, not proof of
candidate discrimination. Its primary uncertainty is a 10,000-replicate bootstrap
over formula clusters of per-query true minus its full eligible-donor mean;
the 100 donor-resampling percentiles remain descriptive. Each check is
SUPPORTED (lower CI >0), CONTRADICTED (upper CI <=0), or INSUFFICIENT
(n<10 or interval crosses zero). Overall chemistry evidence is reported with
these three states. Binary MA1A_RXN_CHEMISTRY_GATE is PASS only if all primary
Control-2 checks are SUPPORTED and there is no sufficiently powered
CONTRADICTED Control-1 check; otherwise it is FAIL (no authorization to train
reaction fusion). Missing null cohorts remain INSUFFICIENT and do not by
themselves assert chemical failure. No post-reading weight, feature or threshold
search will be used to rescue a failed gate.

The revised chemistry report returns **`MA1A_RXN_CHEMISTRY_GATE: FAIL`**.
The current mass/formula proxy adds exactly zero support beyond independent
single-view endpoint matches on every complete candidate pair. This rejects the
proxy as new evidence; it does not show that a learned reaction model cannot
work. Enveda natural products has only 2/22 eligible error pairs with all four
simulations, so its candidate result is **INSUFFICIENT**. Public natural products
has 21/213 complete error pairs. Its raw true-minus-rival difference is
`+0.0067865743 [-0.0123249300, +0.0291955379]` unweighted and
`+0.0014788710 [-0.0211913281, +0.0276479228]` with intensity salience. Both
residual differences beyond the factorized single-view comparator are
`0.0 [0.0, 0.0]`. All-eligible secondary results also have zero residual.

The overall evidence status is CONTRADICTED when any primary or null check is
CONTRADICTED; otherwise a failed binary gate has status INSUFFICIENT. Here the
Public residual checks determine that label. Both raw Public differences and
the sparse Enveda candidate checks are INSUFFICIENT. The candidate score merges
shared-neutral, H-rearrangement and complementary relations into one edge mask;
it does not require the simulated edge to match the observed edge's particular
relation type. Its cross-view coverage is a subset of independent endpoint
coverage, so the residual cannot be positive for an individual candidate. The
observed zero residuals establish redundancy of this merged proxy.

Control 1 does detect molecule-specific correspondence. Public natural products'
shared-neutral matched-peak fraction exceeds its same-formula null by
`+0.0236359836 [0.0045327717, 0.0426533733]` (115 queries), and its mass-matched
null by `+0.0690152562 [0.0568494316, 0.0820858908]` (286 queries). Enveda's
mass-matched difference is `+0.1910367268 [0.1075052794, 0.2888003706]` (15
queries). Enveda's same-formula H+/H- cohort has only 2 queries and its H+/Na
cohort has none. These results establish molecule specificity where powered;
they do not establish candidate discrimination beyond the existing GLACIER views.

Float32 and float64 differ on 0/6,588 Enveda binary event cells and 2/44,460
Public natural products cells. Each dataset has one underlying peak-edge flip;
the largest distance from the 15-ppm boundary is 3.24 and 31.02 microdaltons,
respectively. The report records all denominators and margins. Tests cover
clearly interior/exterior masses, all ten carrier states, retained-carrier
complementary sums, and single/double-water differences in both directions.

The chemistry proxy extends the negative evidence in graveyard #85 and #87:
formula-level fragment or loss feasibility can be real chemistry while adding
no information after the existing spectral channels. No ranking changes or
board forecast follow from this study. `judge.py` ranking comparisons are not
applicable to this read-only diagnostic; it changes no ranked output. The
structured chemistry report and per-molecule rows are the decision record.

The raw leakage audit found **10 direct-hit W13 molecule IDs**. Three occur in
real spectra, six in GLACIER simulation queries, and one is negative-only.
`T25 [M+Na]+` includes `YJQPYGGHQPGBLI` (mol_idx 1597004). The raw report's
98 is a sum across source/key comparisons, not 98 distinct molecules. There
are no identity resolution failures, sidecar mismatches or CSR formula errors.
The banned union is 15,469 keys; it includes additional permitted dev aliases
beyond the historical 15,330-key builder set.

The reversible sampler mask propagates the bans through connected components
of all three identity keys. It excludes **11 molecule IDs** in banned components
and **1,300 duplicate identity representatives**, retaining **1,703,937** unique
identity components. Query rows take priority over negative-only rows, then
mol_idx breaks ties. The mask changes no input file or SMILES. It applies to
positive groups and the CSR negative mask. These are sampler controls, not a
claim that the source packs or previous checkpoints were leak-free. Raw Na
counts/overlap are audited before masking; retained counts are reported separately.

Final entry points use read_guard.py to validate positive predicates before
reading protected payloads and to save measured read receipts. It handles file
objects through their name, checks pandas paths before pandas opens them, and
checks returned fold columns. Early retained readings predate these aggregate
receipts; their scripts used explicit filters and filtered helper caches. No
machine receipt is claimed for those early readings. Final reports are rerun
with receipts, including the cached identity audit. No locked external check is
read to construct the exclusion mask.

The zero-overlap claim is limited to the recorded banned union: expanded dev
fold-0..4 aliases and the permitted frozen/protected helper keys. It does not
certify that the packs contain no external-check molecules or missing aliases
of those molecules. No CASMI identity audit was performed. The ten newly found
dev aliases show why that distinction matters.

The guard wraps `pq.read_table`, `pd.read_parquet`, `pq.read_schema` and Python
opens of locked paths. It does not wrap `pq.ParquetFile` or `pyarrow.dataset`
payload reads. The run path uses `ParquetFile` for the unprotected GLACIER
simulation store; protected-table readers use the wrapped, filtered interfaces.
The receipts describe those measured interfaces and are not a general I/O sandbox.

Completed leakage and sampler measurements:

The RAW source-pack leakage gate FAILS: 10 direct-hit W13 molecule IDs overlap the banned union (15,469 keys, including 579 protected keys). The 98 source/key total repeats the same molecules across rows and representations. Identity recomputation and sidecar checks have zero failures. The separate sampler allowlist excludes complete identity components and has zero retained overlaps on all three keys.

| Source | Rows | Molecules | IK14 | Standardized | Tautomer | Overlaps |
|---|---:|---:|---:|---:|---:|---:|
| real_spectra | 1,505,789 | 255,256 | 255,256 | 255,256 | 254,671 | 7 |
| sim_glacier_v2 | 1,039,012 | 420,305 | 420,305 | 420,305 | 420,257 | 16 |
| negative_slate_molecules | 17,828,410 | 1,551,026 | 1,551,026 | 1,551,026 | 1,549,842 | 20 |
| negative_slate_queries | 675,414 | 675,414 | 675,414 | 675,414 | 674,778 | 23 |
| all_w13_molecules | 1,705,248 | 1,705,248 | 1,705,248 | 1,705,248 | 1,703,980 | 26 |
| t25_na | 80,000 | 80,000 | 80,000 | 80,000 | 79,969 | 3 |
| t25_sidecar | 80,000 | 80,000 | 80,000 | 80,000 | 79,969 | 3 |

| K | Median / p95 / mean collate ms | Empirical E[V] | Real / GLACIER / T25 view fraction | Small-slate frequency | Repeated acquisition draws |
|---|---|---:|---|---:|---:|
| 4 | 0.4526 / 0.6941 / 0.4788 | 2.411375 | 0.500000 / 0.473874 / 0.026126 | 0.214875 | 6,138 |
| 8 | 0.4681 / 0.7038 / 0.4898 | 2.409375 | 0.500000 / 0.474501 / 0.025499 | 0.431250 | 6,057 |

Each arm sampled 1,000 microbatches. Real views equal all simulated views exactly in every batch. T25 stays at or below 10% of simulated views and uses only sodium on overlapping molecules. The raw-spectrum collate gate passes; graph, tokenizer and augmentation costs remain outside this timing.

Collation timing also excludes `sampler.sample()`, whose measured mean is
0.4733 ms for K=4 and 0.4650 ms for K=8. Adding the measured mean sampling and
collation costs gives 0.9521 and 0.9548 ms. No combined p95 was measured.

The clean-overlap, selected-leak, sidecar-mismatch and styling report fields
contain assertion-backed constants after their checks succeed, rather than
independent counters. The PG-01 zero flag verifies that styled views never
request PG-01 in this prototype; augmentation itself is outside the benchmark.
The saved selected IDs and identity arrays support separate recomputation,
which the Astra reviewer performed before accepting the zero-overlap result.

Raw packs remain unchanged and unsafe for unmasked training. Exclusion counts and the clean mask are recorded in sampler_allowlist_manifest.json. Input files and SHA-256 digests are recorded in input_artifact_manifest.json. Recomputed identity arrays and sampled query/negative molecule IDs stay in this worktree's build/w15_ma0b_hygiene/, with paths, sizes and digests in the reports. Retain them for read-only review; no main/build installation occurred.

All ten direct hits map to permitted dev `plain_ik14` aliases: eight Public
natural products cases and two GNPS timsTOF stress cases. None map to the
protected/frozen-helper key set, Enveda natural products or TIMS Bench plant
standards. The exact case/key provenance is in ban_provenance.json. Raw T25
counts are 80,000 Na rows and 75,812 GLACIER-overlap identities; the conservative
clean representative mask retains 79,838 Na rows and 75,799 overlapping IDs.
It drops aliases rather than remapping additional acquisitions to a representative.
The prototype has zero retained overlaps with the recorded banned union; it cannot certify the unchanged packs
as zero-overlap inputs. Any future trainer must apply this mask (including to
negatives) or rebuild its inputs under the expanded ban semantics.


Final verification on code commit `fc5602d2`: focused tests **44 passed**;
repository fast suite **1,464 passed, 16 skipped, 9 warnings**; branch preflight
**7/7 PASS, exit 0**. `verification.json` stores the actual subprocess exit codes,
commands and retained log hashes. The first verification receipt is preserved
as `verification_initial.json`; it failed static recognition of the forbidden-path
denial list and detected its own newly generated untracked result file. The guard
now names its denial list explicitly, and progress receipts are written outside
the result directory before the final receipt. Both issues were corrected before
the successful final run. All six data-entrypoint receipts completed with zero
denied attempts and measured flags `casmi_files_read=0`, `sealed_1_3_read=false`,
`external_check_read=false`.

Fresh Astra review (board #102) and Fable review (#108) both returned PASS at
`d36e7019`, with no blockers. Astra independently recomputed the statistics,
identity mask and source counts. Fable audited code and saved records without
shell access; its requested numerical and diff checks are covered by Astra's
audit. These verdicts accept the diagnostic and masked sampler evidence; raw
leakage and chemistry gates remain FAIL. `review_receipt.json` records their
scope. The preregistered gate paragraph remains byte-for-byte unchanged from
`cd764424`.

For integration, retain all independent graveyard entries when resolving the
shared append conflict. Install the recorded identity arrays and mask in the
main build directory before removing this worktree if a future trainer needs
them. A proposed CURRENT/HISTORY note is that expanded dev identity exclusions
found eight Public natural products and two GNPS timsTOF stress molecules in W13;
Enveda natural products and TIMS Bench plant standards have no detected overlap.
No protected document or source pack was changed here.
