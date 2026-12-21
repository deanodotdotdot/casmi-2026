# The pipeline's recall on the legacy dev tiers

**These are the legacy dev tiers, kept as a second reading.** A change to the pipeline is tested on the
[evaluation datasets](evaluation/README.md), under their own names: Enveda natural products, TIMS Bench plant
standards, Public natural products, GNPS timsTOF stress, CASMI 2022 transfer and CASMI 2017
([the pipeline's reading on them](evaluation/pipeline_readings.md)). The names on this page are older:

- **tier 1, test-like**: the 188 molecules of the Enveda natural products and TIMS Bench plant standards datasets.
- **tier 1, GNPS uploads**: timsTOF spectra uploaded to GNPS, the source of GNPS timsTOF stress.
- **tier 2**: 3,172 molecules of the public libraries, measured on other instruments; it overlaps Public natural
  products.

How far the answer gets through the stages built so far: is its molecular formula among the formulas the
[enumerator](../formula/README.md) writes for the molecule, does the [formula scorer](../formula_rank/README.md)
rank it within the first k, is the answer among the known isomers the [isomer stage](../formula_to_isomer/README.md)
hands on, and where does the [ranking stage](../isomer_rank/README.md) place it? This page is written by
`scripts/recall.py` from the stages' committed records, so every
figure is the records'. When a change moves a stage's legacy records, re-run the script, with `--log "what changed"` to
add the reading to the history below.

## Where it stands

| set | molecules | formulas per molecule (median) | answer's formula enumerated | @1 | @3 | @5 | @10 | @20 | @50 | @100 | mass alone @10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 100 | 100.0 % | 80.3 % | 88.8 % | 90.4 % | 94.7 % | 97.3 % | 98.4 % | 98.4 % | 44.1 % |
| tier 1, GNPS uploads | 1,958 | 154 | 94.1 % | 38.3 % | 54.7 % | 60.6 % | 67.7 % | 74.5 % | 80.4 % | 85.1 % | 28.4 % |
| **tier 1, all** | 2,146 | 150 | 94.6 % | 41.9 % | 57.7 % | 63.2 % | 70.0 % | 76.5 % | 82.0 % | 86.3 % | 29.8 % |
| **tier 2, all** | 3,172 | 152 | 99.1 % | 57.7 % | 70.4 % | 75.2 % | 80.1 % | 84.5 % | 89.7 % | 92.3 % | 72.7 % |

- **Recall at k**: the share of the set's molecules whose answer's formula is enumerated and ranked within the first k
  by the scorer's `llr`, ties counted against the answer. The denominator is every molecule in the set: a molecule
  whose answer is not enumerated counts as a miss, and so does one with no spectrum the scorer can use
  (11 in tier 1, 2 in tier 2).
- **Mass alone**: the same reading with the formulas ordered by their distance from the consensus mass, the baseline
  the scorer has to beat.
- **Large tables**: a molecule with more than 10,000 formulas is scored on its answer and a uniform sample of
  10,000, and its rank is the sample's scaled to the table (41 molecules in tier 1,
  231 in tier 2).
- **The sets**: tier 1 is read without its final held-out slice (488 molecules,
  `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`). Its test-like slice, the Enveda NP examples and the
  TIMS-Bench spike-ins (`np`, `tb`), is the closest to the hidden test and the reading to trust; its GNPS uploads are
  foreign libraries, some of whose precursors are recorded 10–20 ppm off (the enumerator's misses). Tier 2 is the public libraries; some of them compute
  the precursor from the structure (multims2), where mass alone is unbeatable by construction.

### Through the isomer stage

The [isomer stage](../formula_to_isomer/README.md) hands on a molecule's formulas *that have a known structure*, in the scorer's order, while one structure of the formula keeps a posterior of at least 1.4e-05 (the cut by share: the first such formula always, at most 100), and every known structure filed under them, unranked.

| set | molecules | answer's formula handed on | answer among the candidates | formula handed on, answer not found | candidates per molecule (median) | (p90) |
|---|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.9 % | 98.9 % | 0 | 3,234 | 11,066 |
| tier 1, GNPS uploads in a database | 948 | 95.1 % | 95.1 % | 0 | 4,458 | 12,539 |
| tier 1, GNPS uploads in no database | 1,010 | 85.5 % | 85.5 % | 0 | 836 | 6,114 |
| **tier 1, all** | 2,146 | 91.0 % | 91.0 % | 0 | 2,037 | 10,832 |
| **tier 2, all** | 3,172 | 96.6 % | 96.6 % | 0 | 3,788 | 11,718 |

- **Answer among the candidates**: a candidate's competition key equals the answer's, exactly. The denominator is every
  molecule in the set.
- **Only formulas with a known structure are walked**: a formula under which the index files nothing is passed over. The scorer scores every such formula
  of every table, so no rank here is estimated from a sample.
- **The cut by share** gives few formulas where the scorer is decisive and many where its scores are flat; its posterior, its threshold and its reading on
  the evaluation datasets: [formula_to_isomer/posterior_cut.md](formula_to_isomer/posterior_cut.md).
- **In no database**: every dev molecule is in the list of known structures through the library that measured it, so
  this row is not what a molecule in no database gets. On the hidden test such a molecule is a miss by construction.

The same at each cut the stage was run with (`--cut share`, the default; `--cut top --top N`, the fixed cuts):

| set | answer among the candidates: by share | top 20 | top 50 | top 100 | candidates per molecule (median / p90): by share | top 20 | top 50 | top 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 98.9 % | 98.4 % | 99.5 % | 100.0 % | 3,234 / 11,066 | 3,828 / 15,822 | 4,826 / 16,259 | 6,224 / 16,292 |
| tier 1, GNPS uploads in a database | 95.1 % | 89.6 % | 95.1 % | 97.3 % | 4,458 / 12,539 | 3,892 / 14,660 | 5,884 / 16,868 | 7,005 / 17,269 |
| tier 1, GNPS uploads in no database | 85.5 % | 81.2 % | 87.3 % | 89.3 % | 836 / 6,114 | 649 / 7,042 | 891 / 9,076 | 936 / 9,335 |
| **tier 1, all** | 91.0 % | 86.4 % | 91.8 % | 93.8 % | 2,037 / 10,832 | 1,326 / 12,388 | 2,190 / 14,456 | 2,748 / 14,720 |
| **tier 2, all** | 96.6 % | 92.2 % | 96.3 % | 97.9 % | 3,788 / 11,718 | 3,721 / 13,368 | 5,313 / 14,685 | 6,244 / 15,248 |

### Through the ranking stage

The [ranking stage](../isomer_rank/README.md), tier 0, scores every candidate by its class prior (q = 0.333 to the
PubChem-only class), its literature counts and its formula's score, sorts each molecule's candidates once with its library
hits (mean cosine 0.7) first, and the submission takes the first 25. Read three ways: with the library off; with
**no public spectrum** (every reference spectrum of the answer's key hidden); and **with public spectra** (only the
query spectra and their twins hidden), over the molecules that still have a reference spectrum of the answer.

| set | molecules | library off: hit@1 | hit@5 | hit@25 | MRR@25 | no public spectrum: hit@1 | hit@5 | hit@25 | MRR@25 | with public spectra: molecules read | hit@1 | hit@5 | hit@25 | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 63.8 % | 89.9 % | 96.3 % | 0.752 [0.701, 0.804] | 46.3 % | 87.2 % | 95.7 % | 0.638 [0.587, 0.689] | 188 | 78.2 % | 93.6 % | 97.9 % | 0.853 [0.813, 0.891] |
| tier 1, GNPS uploads in a database | 948 | 32.8 % | 55.1 % | 65.8 % | 0.426 [0.398, 0.453] | 29.4 % | 54.4 % | 65.8 % | 0.404 [0.378, 0.432] | 818 | 77.9 % | 86.7 % | 90.1 % | 0.818 [0.793, 0.843] |
| tier 1, GNPS uploads in no database | 1,010 | 0.0 % | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | 0.0 % | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | 5 | 0.0 % | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] |
| **tier 1, all** | 2,146 | 20.1 % | 32.2 % | 37.5 % | 0.254 [0.237, 0.271] | 17.1 % | 31.7 % | 37.5 % | 0.234 [0.218, 0.251] | 1,011 | 77.5 % | 87.5 % | 91.1 % | 0.821 [0.798, 0.841] |
| **tier 2, all** | 3,172 | 31.3 % | 57.5 % | 81.8 % | 0.432 [0.417, 0.447] | 28.1 % | 56.2 % | 81.5 % | 0.407 [0.394, 0.421] | 3,148 | 78.5 % | 89.5 % | 94.2 % | 0.834 [0.823, 0.846] |

- **Denominators**: every molecule of the set; an answer not among the candidates, or ranked below 100, is a miss. The
  GNPS uploads in no database are misses by definition, in their row and in tier 1's total. MRR@25 with its 95 %
  bootstrap interval.
- **Weights**: a = 3.891 and λ = 0.0999, fitted on tier 2 and the GNPS uploads in a
  database; those two sets are read with weights cross-fitted without their fold, the test-like slice with the shipped
  ones. By PubMed stratum, re-weighted, by ion mode and at other q: [isomer_rank/recall.md](isomer_rank/recall.md).

**Tier 1** adds b times the archived contrastive ranker's cosine (a = 2.4293, λ = 0.018, b = 24.4764; the same
sets, readings and cross-fitting); the last column of each reading is tier 1 minus tier 0, paired by molecule. The stage
runs tier 0 by default. All of tier 1's readings, its bars and its blind control:
[isomer_rank/tier1.md](isomer_rank/tier1.md).

| set | molecules | library off: hit@1 | hit@25 | MRR@25 | minus tier 0 | no public spectrum: hit@1 | hit@25 | MRR@25 | minus tier 0 | with public spectra: molecules read | hit@1 | hit@25 | MRR@25 | minus tier 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 44.7 % | 94.2 % | 0.596 [0.542, 0.650] | -0.156 [-0.217, -0.089] | 33.5 % | 94.2 % | 0.525 [0.473, 0.577] | -0.113 [-0.167, -0.055] | 188 | 74.5 % | 96.3 % | 0.818 [0.770, 0.863] | -0.035 [-0.074, +0.001] |
| tier 1, GNPS uploads in a database | 948 | 42.2 % | 79.8 % | 0.529 [0.501, 0.557] | +0.102 [+0.072, +0.134] | 39.0 % | 79.8 % | 0.507 [0.480, 0.535] | +0.103 [+0.076, +0.132] | 818 | 76.2 % | 88.6 % | 0.797 [0.772, 0.821] | -0.021 [-0.038, -0.003] |
| tier 1, GNPS uploads in no database | 1,010 | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 5 | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] |
| **tier 1, all** | 2,146 | 22.6 % | 43.5 % | 0.286 [0.268, 0.303] | +0.032 [+0.017, +0.047] | 20.2 % | 43.5 % | 0.270 [0.254, 0.286] | +0.035 [+0.022, +0.049] | 1,011 | 75.5 % | 89.6 % | 0.797 [0.774, 0.819] | -0.023 [-0.040, -0.008] |
| **tier 2, all** | 3,172 | 46.1 % | 89.2 % | 0.581 [0.567, 0.596] | +0.149 [+0.131, +0.164] | 40.4 % | 89.1 % | 0.541 [0.527, 0.555] | +0.134 [+0.118, +0.148] | 3,148 | 80.0 % | 94.8 % | 0.850 [0.838, 0.861] | +0.016 [+0.009, +0.021] |

### Tier 2 by library

| library | molecules | formulas per molecule (median) | answer's formula enumerated | @1 | @3 | @5 | @10 | @20 | @50 | @100 | mass alone @10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pluskal_ms2 | 821 | 220 | 99.8 % | 65.8 % | 80.3 % | 84.3 % | 87.7 % | 90.7 % | 95.0 % | 97.2 % | 86.1 % |
| mona | 615 | 142 | 98.9 % | 63.1 % | 75.3 % | 80.2 % | 83.9 % | 88.5 % | 93.2 % | 94.6 % | 68.0 % |
| gnps | 492 | 104 | 98.0 % | 60.2 % | 71.7 % | 75.8 % | 81.5 % | 85.0 % | 90.0 % | 93.1 % | 61.4 % |
| massbank | 430 | 56 | 99.3 % | 63.5 % | 74.4 % | 78.6 % | 84.7 % | 87.4 % | 91.4 % | 94.0 % | 81.6 % |
| riken | 339 | 279 | 98.2 % | 28.3 % | 36.6 % | 43.7 % | 50.1 % | 56.9 % | 65.2 % | 70.8 % | 38.3 % |
| multims2 | 272 | 179 | 99.6 % | 47.4 % | 65.1 % | 71.7 % | 77.6 % | 86.0 % | 93.4 % | 96.3 % | 99.6 % |
| gnps_reframe_orbitrap:REFRAME-POSITIVE-LIBRARY | 67 | 119 | 100.0 % | 40.3 % | 56.7 % | 62.7 % | 73.1 % | 83.6 % | 89.6 % | 92.5 % | 58.2 % |
| 15 smaller libraries | 136 | 97 | 99.3 % | 60.3 % | 73.5 % | 76.5 % | 80.9 % | 83.1 % | 88.2 % | 90.4 % | 64.0 % |

### By mass band (Da)

| band | tier 1: molecules | enumerated | @1 | @10 | @100 | tier 2: molecules | enumerated | @1 | @10 | @100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 157-300 | 307 | 97.7 % | 71.0 % | 87.3 % | 97.1 % | 1,114 | 98.8 % | 74.9 % | 92.5 % | 98.1 % |
| 300-500 | 1,262 | 95.2 % | 41.0 % | 72.5 % | 89.7 % | 1,489 | 99.3 % | 53.2 % | 78.7 % | 93.0 % |
| 500-700 | 547 | 91.6 % | 27.4 % | 55.4 % | 72.9 % | 358 | 98.6 % | 31.3 % | 62.6 % | 83.2 % |
| 700-900 | 25 | 96.0 % | 40.0 % | 48.0 % | 72.0 % | 148 | 99.3 % | 33.8 % | 48.0 % | 70.9 % |
| 900-1200 | 5 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 63 | 100.0 % | 68.3 % | 68.3 % | 76.2 % |

## History

Logged with `--log`: the headline sets, the formula's recall at 1 / at 10; and, once the ranking stage has records, its
MRR@25 with no public spectrum / with public spectra (tier 1 test-like · tier 1 all · tier 2 all).

| date | what changed | tier 1, test-like | tier 1, all | tier 2, all | ranking: MRR@25 | records |
|---|---|---:|---:|---:|---|---|
| 2026-11-10 | First reading. Enumerator: ±10 ppm with the precision term, the ten elements. Scorer: peak decomposition, Dalton chance term, PI 0.6, no prior (revision 1's records; revision 3 kept its default scores, revision 4 moved no tier-1 rank, tier 2 not re-scored). | 80.3 % / 94.7 % | 41.9 % / 70.0 % | 57.7 % / 80.1 % |  | stage 14ef9c9-dirty, scorer scorer_rank_peaks, revision 1, 23d5762-dirty |
| 2026-11-10 | The ranking stage, tier 0 (pipeline/isomer_rank): class prior at q one third, literature counts, formula score, library hits at a mean cosine of 0.7 first; its first reading. The formula stages' records are unchanged. | 80.3 % / 94.7 % | 41.9 % / 70.0 % | 57.7 % / 80.1 % | 0.635 / 0.847 · 0.226 / 0.778 · 0.390 / 0.798 | stage 14ef9c9-dirty, scorer scorer_rank_peaks, revision 1, 23d5762-dirty, ranking ea2d650-dirty, a 3.6447, lambda 0.093, q 0.333 |
| 2026-11-12 | The isomer stage's default cut is by share (a formula is handed on while one of its structures keeps a posterior of at least 1.4e-5, at most 100 formulas), in place of the first 20; the ranking weights fitted again on its lists (tier 0: a 3.891, lambda 0.0999; tier 1: a 2.4293, lambda 0.018, b 24.4764). The formula stages' records are unchanged. | 80.3 % / 94.7 % | 41.9 % / 70.0 % | 57.7 % / 80.1 % | 0.638 / 0.853 · 0.234 / 0.821 · 0.407 / 0.834 | stage 14ef9c9-dirty, scorer scorer_rank_peaks, revision 1, 23d5762-dirty, ranking 0f972f2-dirty, a 3.891, lambda 0.0999, q 0.333 |

## The records behind it

- **Enumerator**: [`formula/stage_t1.json`, `stage_t2.json`](../formula/README.md) (commit 14ef9c9-dirty: ±10 ppm, widened by the precursor label's precision,
  elements CHNOPSFClBrI) and the reading `formula/recall_t1.csv`, `recall_t2.csv`.
- **Scorer**: [`formula_rank/scorer_rank_peaks_t1.csv`, `_t2.csv`](../formula_rank/README.md) and their
  records (commit 23d5762-dirty, `score.py` revision 1: PI
  0.6, the Dalton chance density, prior 0.0). The scorer records were made by revision 1 of `score.py`; the module is now revision 4 (its `VERSION` note says what changed), so re-score both tiers to bring this reading up to date.
- **Isomer stage**: in `formula_to_isomer/`, `recall_share_t{1,2}.json`, `recall_top20_t{1,2}.json`, `recall_top50_t{1,2}.json`, `recall_top100_t{1,2}.json` ([the stage](formula_to_isomer/README.md)) and their per-molecule `.csv` (commit a05d33b-dirty; the index of 90,476,057 known structures under 2,857,800 formulas, built at 5ad786b-dirty; scores `/home/dean/mass-spec/build/formula_to_isomer/tier1/formula_rank`, `/home/dean/mass-spec/build/formula_to_isomer/tier2/formula_rank`, restricted to the formulas with a known structure).
- **Ranking stage**: [`isomer_rank/recall_t1.json`, `_t2.json`](isomer_rank/README.md) and their per-molecule `.csv` (commit 0f972f2-dirty; the reference file of 2,235,970 spectra under 274,785 keys, built at ea2d650-dirty; the weights in `isomer_rank/fit.json`).
