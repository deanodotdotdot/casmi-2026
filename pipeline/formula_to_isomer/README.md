# pipeline/formula_to_isomer: from the best-scored formulas to their known isomers

The third stage of the new pipeline: the [formula scorer](../formula_rank/README.md) scores each query molecule's
formulas, and this stage hands on the best of them that have a known structure and returns every known structure
filed under each: the *known isomers*. Design and the measurements behind it:
[formula → isomers](../docs/formula-to-isomers.md), [pipeline/results/formula_to_isomer](../results/formula_to_isomer/README.md).
The decisions of 10 November 2026 fix the index and the walk. Since 12 November 2026 the stage decides how many
formulas to hand on from a probability it gives each formula (the cut by share, below); before that it handed on a
fixed 20. Its readings on the evaluation datasets: [posterior_cut.md](../results/formula_to_isomer/posterior_cut.md).

[`pipeline/run.py`](../run.py) runs the chain from a spectra file to these candidates, and the ranking stage
([`pipeline/isomer_rank`](../isomer_rank/README.md)) orders them for the submission.

It imports `pipeline.formula` (the formula key and the validity rules of `rules.py`) and `pipeline.formula_rank` (to
read the scorer's table), and nothing from the legacy pipeline; only the tests compare it with the archive.

## What the stage does

**Built once, offline: the index.** The list of known structures is the table the legacy pipeline assembled,
`build/pool/pool.parquet` (93,003,451 entries: COCONUT, the spectral libraries' molecules and PubChem's organic
single-component compounds), read only as a list of structures. Each entry is:

1. parsed with RDKit; dropped when it does not parse or has a `.` (several components);
2. **stripped of isotope labels** when it has any: filed under its unlabelled formula, and its SMILES re-written with
   every atom's isotope set to 0 (a deuterium becomes an explicit `[H]`, which RDKit removes again on parsing). Every
   other entry keeps its SMILES exactly as the list gives it;
3. filed under the formula of its **neutral form**, without editing the structure: its formula with one hydrogen removed
   per positive charge and one added per negative charge (H′ = H − q, q the net formal charge). A carboxylate
   `CC(=O)[O-]` is filed under C2H4O2, a protonated amine `C[NH3+]` under CH5N, a quaternary ammonium cation under its
   formula minus one H; a zwitterion is unchanged. The stored SMILES keeps its charges;
4. dropped when that formula holds an element outside the ten, H′ < 0, a count beyond the formula key's field, or fails
   the formula stage's rules (carbon ≥ 1, parity, RDBE ≥ 0);
5. given the **competition's identity key**, computed on the stored SMILES by the scorer's recipe exactly (stereo
   removed, RDKit's canonical tautomer, the InChIKey's first block; the InChIKey of the stereo-stripped molecule if the
   tautomer step raises; dropped when that raises too), equal bit for bit to
   `legacy-pipeline/benchmark/scorer.py:key_and_composition` under RDKit 2026.03.3;
6. **one entry per competition key within a formula**: of the entries sharing (formula key, competition key) the index
   keeps one structure, preferring a biological entry, then the larger `pmid_count +
   patent_count`, then the lowest non-negative `cid`, then the SMILES string; the group's source flags are OR-ed and its
   counts take the maximum. The kept entry's own `smiles`, `charge` and `labelled` are the row's, and its `cid`; when
   the kept entry is not in PubChem and another of the group is, the row takes the group's lowest `cid`, so a row shows
   PubChem membership whenever any of its entries had it (that `cid` is a compound with the row's competition key, not
   necessarily its stored structure). A competition key filed under two formula keys keeps both rows.

**Per query molecule: the walk and the lookup.** The stage reads the scorer's table (contract `scores/v1`, below) and
walks each molecule's formulas in the scorer's order: **`llr` descending, then formula key ascending**. It hands on
the formulas that have **at least one entry in the index** until the cut ends the walk (the cut by share, below); a
formula without an entry is passed over and does not count, and a formula without a score (`llr` NaN) is not ranked.
The order has no ties. Each formula's key is found in the index's sorted distinct keys by binary search, and every
entry filed under it is a candidate. No mass window, no filter by source, no generated structure, no ranking, no
further deduplication.

In the pipeline the scorer scores only the formulas with a known structure (`--restrict-to` the index's
`formula_keys.npy`), so nothing is passed over and the cut is the first rows of each molecule. The stage still checks
every formula against the index, so it gives the same cut from a table that scored every formula; when the table was
restricted, the stage refuses it unless the restriction was this index's `formula_keys.npy` (compared by SHA-256),
since a formula with an entry could otherwise have gone unscored.

**Per formula and per molecule: the posterior and the confidence** (`posterior.py`; since stage version 3). The stage
hands on known structures only, so it asks one question: if the answer is a known structure of one of the molecule's
scored formulas, which formula is it? Every known structure is equally likely before the spectra are read, so a formula
with `n` structures in the index starts with a share proportional to `n`. The scorer's `llr` is the evidence, scaled by
one fitted number, `A` = 4.8:

    posterior(f) = n(f) · exp(A · llr(f)) / the same summed over the molecule's scored formulas with a known structure

The molecule's **confidence** is the posterior on the formulas handed on: the probability that the answer's formula is
among them. It sees a formula ranked below the cut. It does not see a formula the enumerator never wrote, and it does
not see a structure the index does not hold: the list of an unlisted molecule looks like any other. Both are written
under either cut.

**The cut by share** (`--cut share`; the default since 12 November 2026). The walk stops at the first formula whose
posterior per known structure is below `--min-share` (1.4e-5). The molecule's first formula with a known structure is
always handed on, and `--top` (100 under this cut) is the most. For a fixed number of candidates over all molecules
this is the cut that holds the most posterior: a candidate is kept exactly when its own probability is above one
threshold, the same for every molecule. Decisive scores give few formulas; flat scores give many. `min_share` is set
so that the cut hands on as many candidates in all as the fixed cut of 20 did on the evaluation datasets ("Measured",
below).

**The fixed cut** (`--cut top`; the default until then). The walk stops after `--top` formulas with a known structure
(20): exactly that many, or every scored formula with an entry when a molecule has fewer.

## Modules

| module | what it holds |
|---|---|
| `structures.py` | `neutral_form(smiles)`: the formula key an entry is filed under, its stored SMILES, its charge and whether labels were stripped, or why it is dropped (`DROP_REASONS`); `competition_key(smiles)`: the scorer's identity key. Pure functions of a SMILES string |
| `index.py` | the index builder (CLI, `build`): the list cut into chunks of 20,000 rows within its row groups, filed by up to 28 worker processes heaviest first, each writing its own part so that a rerun resumes; then `merge` (one row per formula key and competition key), the sort and the write. `SCHEMA`, `COLUMNS`, `FLAGS` |
| `lookup.py` | `Index`: the index memory-mapped, refused when built with another formula key layout than `rules.KEY_LAYOUT`; `spans(formula_keys)` (one binary search per key, exact match only, `(0, 0)` when absent), `span`, `entries(formula_key)` (a zero-copy slice), `rows(spans)` |
| `posterior.py` | the posterior over a molecule's formulas (`posterior`), the posterior of one structure (`share`) and the molecule's `confidence`; the shipped `A`, `MIN_SHARE`, `TOP_SHARE` and their `PROVENANCE`. Pure numpy |
| `stage.py` | the stage (CLI, `run`): `read` (the scores as the cut reads them), `walk` (the fixed cut), `walk_share` (the cut by share), `cut`, the lookups, the four outputs, the candidates written in batches of whole formulas |
| `recall.py` | the acceptance reading, the only module of the package that reads answers: is the answer's formula among the formulas handed on, and is the answer among the candidates (`key == molecule_key` of the dev tier's answers, exact). The posterior's fit reads answers too, from the results scripts (`pipeline/results/formula_to_isomer/scripts/posterior_cut.py`) |

## Run it

```sh
.venv/bin/python -I pipeline/formula_to_isomer/index.py      # once: build/formula_to_isomer/index/ (about 9 hours on 28 processes)
.venv/bin/python -I pipeline/run.py --spectra build/benchmark/tier1_queries.parquet --out build/formula_to_isomer/tier1 \
    --spectra-state cleaned --no-library --exclude legacy-pipeline/benchmark/frozen/final_slice_t1.txt   # the chain
.venv/bin/python -I pipeline/formula_to_isomer/stage.py --scores build/formula_to_isomer/tier1/formula_rank \
    --out build/formula_to_isomer/tier1/formula_to_isomer_top50 --cut top --top 50    # this stage alone, a fixed cut
.venv/bin/python -I pipeline/formula_to_isomer/recall.py --tier 1 --stage build/formula_to_isomer/tier1/formula_to_isomer
    # the legacy dev tiers: writes pipeline/results/formula_to_isomer/recall_share_t1.{csv,json}
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py fit    # the evaluation datasets: A, min_share, the readings
```

Stage options: `--scores` (the scorer's output directory), `--out`, `--index` (default
`build/formula_to_isomer/index`), `--cut` (`share`, the default, or `top`), `--min-share` (default 1.4e-5), `--top` (the
most formulas: default 100, or 20 under `--cut top`). `pipeline/run.py` takes `--top`, `--cut` and `--min-share` too. Index options: `--list` (default `build/pool/pool.parquet`),
`--out` (default `build/formula_to_isomer/index`), `--processes` (default 28), `--chunk-rows` (default 20,000). The
build writes `parts/part-NNNNN.parquet` as it goes and resumes from them; `parts/plan.json` pins the list and the
chunking, and a rerun with another refuses until `parts/` is deleted.

## The index (`build/formula_to_isomer/index/`)

The index was built under `build/isomers/index/`, before the package was renamed from `pipeline/isomers/`, and was
moved here on 10 November 2026 (the directory itself; nothing was rebuilt). Its files, its filing
(`structures.VERSION`) and its parts (`index.PARTS_VERSION`) are unchanged by the rename.

| file | contents |
|---|---|
| `index.arrow` | the table, an uncompressed Arrow IPC file in record batches of a million rows, sorted by `formula_key` and then `key`, read memory-mapped and sliced by row range: `formula_key` (`uint64`, `rules.pack_keys`), `key` (the competition's identity key), `smiles` (the stored SMILES), `biological` (a biological annotation in the list: COCONUT, a library molecule, or a PubChem compound with an organism or pathway link or a metabolite-database identifier), `cid` (−1: no entry of the row is in PubChem), `pmid_count`, `patent_count`, `n_taxa`, the source flags (`in_coconut`, `in_library`, `in_taxonomy`, `in_pathway`, `in_pubchemlite`, `in_chebi`, `in_norman`, `chebi_id`, `drugbank`, `hmdb`, `kegg`, `lipidmaps`, `metabolights`, `metabolomics_workbench`), `charge` (`int8`, the net formal charge that was shifted) and `labelled` (labels were stripped) |
| `formula_keys.npy` | the distinct formula keys, sorted (`uint64`): the formulas with at least one known structure. The scorer's `--restrict-to` reads it |
| `formula_starts.npy` | the row where each formula's entries start, and the row count last |
| `record.json` | entries read; dropped, by reason; filed with a shifted charge; filed with labels stripped; how often the competition key differs from the list's `molecule_key`; merged; keys under two formulas; rows; formulas; the times and versions. Written last: a directory without it holds no complete index |

## The input (contract `scores/v1`, written by the scorer)

The scoring stage's output directory, defined in [formula_rank/README.md](../formula_rank/README.md#the-output-contract-scoresv1):
`scores.parquet` (`molecule_id`, `formula_key`, the six scores; sorted by molecule, `llr` descending with NaN last,
then the key), `molecules.parquet` (one row per molecule of the enumerator's table) and `record.json`. The stage reads
it through `formula_rank.stage.read_scores`, which refuses a table that breaks the contract (its schema, its order, a
formula twice) and says what to re-run.

## The output (contract `candidates/v1`)

Under `--out`:

| file | contents |
|---|---|
| `candidates.parquet` | one row per (molecule, formula handed on, entry of the index under it), in `molecule_id` order, then by `formula_rank`, then the index's order (competition key): `molecule_id` (string), `formula_key` (`uint64`), `formula_rank` (`int32`, 1 to N: the formula's place among the molecule's formulas with a known structure), `formula_llr` (`float64`, the scorer's `llr`), and the index's other columns (`key`, `smiles`, `biological`, `cid`, the counts, the source flags, `charge`, `labelled`; `index.COLUMNS`). A formula handed on always has at least one row; a molecule without rows has a `status` that says why |
| `formulas.parquet` | one row per (molecule, formula handed on), in the same order: `molecule_id`, `formula_key`, `formula_rank`, `formula_llr`, `n_entries` (`int64`: the formula's known structures, its rows of `candidates.parquet`) and `posterior` (`float64`). Since stage version 3 |
| `molecules.parquet` | one row per molecule of the scorer's `molecules.parquet`, in its order (`molecule_id`): `status`; as in the scorer's table, `n_formulas` (in the enumerator's table), `n_scored` (rows of `scores.parquet`) and `n_unscored` (of those, `llr` NaN: no usable spectrum, or more pairs than the scorer's cap); `n_passed_over` (with a score, with no entry in the index, walked past before the cut ended); `n_taken` (handed on, at most N); `n_candidates`; and, since stage version 3, `n_beyond` (with a score and an entry, not handed on) and `confidence` (`float64`: the posterior on the formulas handed on; 0 when none is) |
| `record.json` | written last: the configuration (`top`, the order, the cut and its `rule`, `min_share` under the cut by share, the posterior's `A` and its provenance, the statuses; no window, source filter, generation or ranking), the inputs (the scores and whether they were restricted; the spectra file the chain read and its SHA-256, carried from the scores' record so that the ranking stage can refuse another), the index (path, the path it resolves to, rows, formulas, commit, the SHA-256 of its `formula_keys.npy`), the counts (molecules by status; formulas scored, as the scorer counts them, and of those unscored; passed over, taken, beyond, candidates, per molecule; the confidence), the timing, the git commit |

The contract is still `candidates/v1`: `candidates.parquet` is unchanged, and the new file and columns are additions.
A directory written before stage version 3 has no `formulas.parquet` and no `n_beyond` or `confidence`; the record's
`version.stage` says which.

A molecule's `status` is one of: `full` (N formulas handed on); `short` (fewer: every scored formula with a known
structure); `below_share` (fewer, under the cut by share alone: the walk stopped at a formula below `min_share`);
`none_known` (no formula with a score has a known structure); `no_usable_spectrum` (no spectrum the scorer
can use, so no formula has a score); `no_formula` (the enumerator wrote none). Nothing is dropped silently: every
molecule of the input has a row, and the record counts each status.

## Measured (10 November 2026)

The stage's table and the recall below are the fixed cuts' on the legacy dev tiers ("tier 1" and "tier 2": the names
are explained on the [legacy recall page](../results/README.md)). The cut by share's readings follow in the next
section.

**The index** (`build/formula_to_isomer/index/record.json`). 93,003,451 entries read; 2,172,063 dropped: 2,097,165
with an element outside the ten, 45,822 failing the rules (36,147 parity, 9,600 RDBE, 75 no carbon), 28,274
unparsable, 494 with H′ < 0, 277 with a count beyond the key, 31 without a competition key, none with several
components. 90,831,388 filed, 1,015,296 of them with a shifted charge and 123,082 with labels stripped. The competition
key differs from the list's `molecule_key` for 3.84 % of the filed entries. 340,277 groups of entries shared a
competition key within a formula (695,608 entries; 355,331 merged away); in 1,858 of them the kept entry has no `cid`
and the row takes another entry's. No competition key is filed under two formulas. 90,476,057 rows under 2,857,800
formulas (median 2 rows a formula, 90th percentile 24, at most 43,835); 10.2 GB. The build took 528 min on 28
processes of the 16-core, 32-thread box: 244 CPU-hours of filing (the heaviest chunk 73 min), then 4 min to merge and
write, peaking near 50 GB.

**The stage**, run by `pipeline/run.py` on the dev tiers (tier 1 without the held-out slice); the counts and seconds
are the stage's records, kept as `stage_record` in `pipeline/results/formula_to_isomer/recall_top{20,50,100}_t{1,2}.json`:

| tier, cut | molecules | full / short / no usable spectrum / no formula | formulas handed on | candidates | seconds |
|---|---:|---|---:|---:|---:|
| tier 1, 20 | 2,146 | 1,475 / 660 / 11 / 0 | 37,366 | 9,161,397 | 5.8 |
| tier 1, 50 | 2,146 | 708 / 1,427 / 11 / 0 | 67,628 | 11,276,842 | 8.1 |
| tier 1, 100 | 2,146 | 268 / 1,867 / 11 / 0 | 88,887 | 12,171,529 | 8.7 |
| tier 2, 20 | 3,172 | 2,151 / 1,018 / 2 / 1 | 52,653 | 17,395,880 | 9.1 |
| tier 2, 50 | 3,172 | 1,306 / 1,863 / 2 / 1 | 102,641 | 21,728,519 | 12.3 |
| tier 2, 100 | 3,172 | 596 / 2,573 / 2 / 1 | 147,458 | 23,663,629 | 12.8 |

No molecule is `none_known`, and no formula was passed over: the scorer was restricted to the index's keys. The
lookup's peak memory at tier 2, cut 100, was 8.2 GB resident, of which 7.4 GB were pages of the memory-mapped index
and 0.9 GB the stage's own.

**Recall** (`recall.py`; `pipeline/results/formula_to_isomer/recall_top{20,50,100}_t{1,2}.{csv,json}`). At every cut
and on both tiers, every dev molecule whose answer's formula is among the formulas handed on has its answer among the
candidates, under that formula:

| set | molecules | answer among the candidates: top 20 | 50 | 100 | candidates per molecule (median / p90): top 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tier 1, test-like (`np`, `tb`) | 188 | 185 | 187 | 188 | 3,828 / 15,822 | 4,826 / 16,259 | 6,224 / 16,292 |
| tier 1, GNPS uploads in a database (`would_be` A or B) | 948 | 849 | 902 | 922 | 3,892 / 14,660 | 5,884 / 16,868 | 7,005 / 17,269 |
| tier 1, GNPS uploads in no database (`would_be` 3) | 1,010 | 820 | 882 | 902 | 649 / 7,042 | 891 / 9,076 | 936 / 9,335 |
| tier 1, all | 2,146 | 1,854 | 1,971 | 2,012 | 1,326 / 12,388 | 2,190 / 14,456 | 2,748 / 14,720 |
| tier 2, all | 3,172 | 2,923 | 3,055 | 3,105 | 3,721 / 13,368 | 5,313 / 14,685 | 6,244 / 15,248 |

The molecules in no database are found through the library entry that measured them; a molecule truly in no database
has no entry to find.

**Against the first run** (`pipeline/results/formula_to_isomer/cut_compare_t{1,2}.json`). The stage's first run took
the plain top 20 of the design measurement's shortlists (`recall_plain_top20_t{1,2}.*`, every formula counted, a large
table's ranks rebuilt or estimated from a sample). At cut 20 the cut over formulas with a known structure finds every
answer that run found, on both tiers, the estimated molecules included (5 in tier 1, 198 in tier 2), and 212 more in
tier 1 (3 test-like, 88 GNPS uploads in a database, 121 in no database) and 244 in tier 2: 182 → 185 of 188 test-like,
1,642 → 1,854 of 2,146 in tier 1, 2,679 → 2,923 of 3,172 in tier 2. On the molecules whose first-run shortlist was
read from unsampled scores, the answer's formula is in the 20 for 97.1 → 98.3 % of the test-like slice (174) and
82.5 → 91.7 % of the GNPS uploads in a database (919), the figures the design note measured in a session, and the
median candidates per molecule go from 3,278 to 4,100 and from 2,845 to 4,044.

## Measured: the posterior, the confidence and the cut by share (11 November 2026)

The full page, written from the records: [posterior_cut.md](../results/formula_to_isomer/posterior_cut.md)
(`posterior_cut.json`, `posterior_cut_external.json`, `cut_through_ranking.json`; `scripts/posterior_cut.py` and
`scripts/cut_through_ranking.py`). Read on the [evaluation datasets](../results/evaluation/README.md), three spectra
offered: the 11,423 molecules of folds 0 to 4 for every fit and choice, and the 762 molecules of the external-check
fold once, at the end, with the shipped values.

**Where the fixed cut loses the answer.** The answer's formula is among the 20 for 83.2 % of the molecules. For 12.6 %
it is scored and sits at places 21 to 100; for 1.5 % beyond 100; for 2.7 % it has no score at all. Most of what the cut
loses is within reach of a deeper cut.

**The fit.** `A` = 4.80, the maximum of the mean log posterior of the answer's formula with each dataset group weighted
equally. The groups do not agree: 6.4 on the timsTOF natural products and on the public natural products, 3.1 on the
GNPS uploads, whose spectra and precursors are rougher. `min_share` = 1.4e-5 is the threshold at which the cut by share
hands on as many candidates in all as the fixed cut of 20 on these molecules.

**The cut by share against the fixed cut**, the answer's formula handed on:

| cut | folds 0 to 4 (11,423) | candidates per molecule (mean) | external check (762) | candidates per molecule (mean) |
|---|---:|---:|---:|---:|
| the first 20 (the default until 12 November 2026) | 83.2 % | 5,486 | 95.4 % | 4,427 |
| the first 50 | 92.0 % | 7,000 | 98.0 % | 5,392 |
| the first 100 | 95.8 % | 7,694 | 99.0 % | 5,830 |
| **by share (the default since)** | **93.3 %** | 5,473 | **98.3 %** | 3,982 |

- At the same number of candidates the cut by share hands on the answer's formula for 10 points more of the fold
  molecules. On the external check it hands it on for 3 points more with a tenth fewer candidates; CASMI 2022 alone
  reads 95.9 → 98.3 %.
- By dataset on the folds: GNPS 78.9 → 91.1 %, public natural products 92.9 → 98.2 %, Enveda 98.2 → 98.8 % (with a
  median 2,988 candidates in place of 3,576).
- The choice of `A` hardly moves it: between 3 and 6.5, with the threshold set again to the same candidates, the cut
  hands on 93.5 to 92.9 %.
- A prior from the number of known structures does not, by itself, buy candidates. Ordering the formulas by the
  posterior and keeping a fixed 20 raises the share handed on to 92.8 %, but with a third more candidates; per
  candidate handed on, the scorer's own order is already the efficient one. The gain is in the depth, which the share
  sets per molecule (measured in a session while the cut was designed; not a record).

**The confidence**, under the fixed cut of 20. It ranks the molecules: AUC 0.825 on the folds (0.83 to 0.88 within a
dataset), 0.914 on the external check. On the folds as a whole it is close to a probability: the answer's formula is
handed on for 34 % of the molecules with a confidence below 0.5, 74 % of those between 0.7 and 0.9, and 96 % of those
above 0.995, where it stops short because some answers have no score. **Its level does not carry from one kind of
spectra to another**: with one `A` it is too high on the GNPS uploads (88.1 % mean confidence where 78.9 % are handed
on) and too low on the clean sets (88.7 % against 92.9 % on the public natural products, 90.7 % against 95.4 % on the
external check). Read it as an order of the molecules, not as a calibrated probability on a new population. Under the cut by share it says little (AUC 0.62): the cut has
spent it.

**Through the ranking stage**, unchanged and with the library off: the cut by share never reads lower.
MRR@25 over every fold molecule, the difference paired by molecule with its 95 % interval:

| dataset | molecules | tier 0: first 20 | by share | difference | tier 1: first 20 | by share | difference |
|---|---:|---:|---:|---|---:|---:|---|
| Enveda natural products | 168 | 0.752 | 0.754 | +0.002 [0.000, +0.006] | 0.567 | 0.570 | +0.003 [−0.001, +0.009] |
| TIMS Bench plant standards | 17 | 0.760 | 0.760 | 0 | 0.564 | 0.564 | 0 |
| Public natural products | 3,226 | 0.346 | 0.359 | +0.013 [+0.010, +0.017] | 0.568 | 0.600 | +0.032 [+0.026, +0.038] |
| … the 844 the ranker never saw | 844 | | | | 0.417 | 0.430 | +0.013 [+0.008, +0.020] |
| GNPS timsTOF stress | 8,012 | 0.296 | 0.327 | +0.031 [+0.028, +0.035] | | | not run |

The answer is within the first 25 for 76.7 → 80.8 % of the public natural products and 44.0 → 51.4 % of the GNPS
uploads under tier 0. On the two timsTOF natural-product sets the cut hands on a sixth fewer candidates (a mean 5,484
→ 4,626 on Enveda) and the order is the same or better. The archived ranker was trained on most of the public natural
products, so their tier-1 row is in-sample for it; the row over the 844 it never saw is the one to read. Tier 1 on the
GNPS uploads was not run (about half an hour).

**The refit test: should it be the default?** (11 November 2026; the page's section of that name, `refit_share.json`,
`refit_share_external.json`, `scripts/refit_on_share.py`.) The ranking stage's weights were fitted on lists cut at 20,
so they were fitted again on the cut by share's lists by the same procedure. That procedure
(`pipeline/isomer_rank/fit.py`) fits and reads on the legacy dev tiers, so this part of the test is on them. Against
the fixed cut with its own weights, paired by molecule ("tier 0" and "tier 1" below are the ranking stage's two
tiers, without and with the ranker):

- **The legacy dev tiers are higher on every reading.** MRR@25 with the library off: 0.749 → 0.752 (tier 0) and 0.572
  → 0.596 (tier 1) on the 188 molecules of Enveda natural products and TIMS Bench plant standards; 0.407 → 0.426 and
  0.491 → 0.529 on 948 legacy timsTOF GNPS uploads that a database lists; 0.415 → 0.432 and 0.551 → 0.581 on the 3,172
  public-library molecules of legacy tier 2. With public spectra the gain is +0.04 to +0.05 on the last two. The
  PubChem-only GNPS uploads alone do not move (0.192 → 0.190 under tier 1).
- **The weights move little under tier 0** (a 3.64 → 3.89, λ 0.093 → 0.100) **and the formula's weight rises under tier
  1** (a 1.59 → 2.43; λ 0.012 → 0.018; b 24.4 → 24.5).
- **The decision reading**, made once on the external check after its rule was written. CASMI 2022 with the query's own
  library twins hidden, the board-like condition: 0.215 → 0.233 under tier 0 (+0.018 [+0.004, +0.033]) and 0.302 → 0.314
  under tier 1 (+0.012 [−0.003, +0.027]), with a seventh fewer candidates. That gain comes from the molecules with
  reference spectra or in the ranker's training set: on the 396 the ranker never saw, tier 0 is flat (+0.001) and tier 1
  reads 0.006 lower, inside its interval [−0.015, +0.003].
- **By the rule written beforehand it qualifies**: no reading is lower with an interval below zero. The test does not
  separate the cut from the refitted weights; it compares what a switch of the default would change, both together.

**The default since 12 November 2026.** `--cut share` is the stage's default, the weights fitted on its lists are
the shipped ones (`pipeline/isomer_rank/weights.py`: tier 0 a 3.891, λ 0.0999; tier 1 a 2.4293, λ 0.018, b 24.4764),
and the legacy records were run again (`recall_share_t{1,2}`, the ranking stage's `recall_t{1,2}`, the
[legacy recall page](../results/README.md)). The change read on the six evaluation datasets, against the pipeline as
it was before it (the fixed cut of 20 with its weights; the page's section "The change of the default on the
evaluation datasets", `refit_share_folds.json`, `refit_share_external.json`):

| dataset | molecules | tier 0, library off | tier 0, twins hidden | tier 1, twins hidden: all | the molecules the ranker never saw |
|---|---:|---|---|---|---|
| Enveda natural products | 168 | 0.752 → 0.754 (+0.002 [+0.000, +0.006]) | 0.828 → 0.834 (+0.006 [+0.000, +0.024]) | 0.788 → 0.796 (+0.008 [+0.000, +0.022]) | the same molecules |
| TIMS Bench plant standards | 17 | 0.760 → 0.760 (+0.000 [+0.000, +0.000]) | 0.912 → 0.912 (+0.000 [+0.000, +0.000]) | 0.824 → 0.824 (+0.000 [+0.000, +0.000]) | the same molecules |
| Public natural products | 3,226 | 0.346 → 0.359 (+0.013 [+0.010, +0.016]) | 0.496 → 0.516 (+0.020 [+0.016, +0.025]) | 0.641 → 0.678 (+0.037 [+0.031, +0.043]) | 0.577 → 0.599 (+0.022 [+0.013, +0.032]) (844) |
| GNPS timsTOF stress | 8,012 | 0.296 → 0.327 (+0.031 [+0.028, +0.035]) | 0.492 → 0.587 (+0.095 [+0.089, +0.102]) | on the evaluation page | on the evaluation page |
| CASMI 2022 transfer | 468 | 0.179 → 0.192 (+0.013 [+0.002, +0.024]) | 0.215 → 0.233 (+0.018 [+0.004, +0.033]) | 0.302 → 0.314 (+0.012 [−0.003, +0.027]) | 0.239 → 0.232 (−0.006 [−0.015, +0.003]) (396) |
| CASMI 2017 | 164 | 0.245 → 0.253 (+0.008 [+0.000, +0.021]) | 0.599 → 0.617 (+0.019 [+0.001, +0.039]) | 0.624 → 0.645 (+0.022 [+0.004, +0.043]) | 0.476 → 0.480 (+0.004 [−0.000, +0.013]) (49) |

MRR@25, before → after, the difference paired by molecule with its 95 % interval. "Twins hidden" is the board-like
condition: the library rule on, the query's own library copies hidden. Tier 0 is the ranking stage without the ranker,
tier 1 with it. The four datasets with folds are read over their molecules of folds 0 to 4; the two CASMI datasets are
the external check, read once (the decision reading above). No dataset reads lower with an interval below zero. The
gain is largest where the fixed cut lost the most answers (GNPS timsTOF stress: the answer among the candidates for
78.9 → 91.1 % of the molecules; Public natural products: 92.9 → 98.2 %). On CASMI 2022 transfer, the set that matches
the public board, the molecules the ranker never saw read the same under tier 0 and 0.006 lower under tier 1, inside
the interval. Tier 1 on GNPS timsTOF stress is not in this table; the
[evaluation page](../results/evaluation/pipeline_readings.md) reads it over all the dataset's molecules: 0.535 → 0.645 (+0.110 [+0.103, +0.117]), and
0.395 → 0.434 (+0.039 [+0.030, +0.047]) on the 2,347 the ranker never saw. That page is the current pipeline's standing reading on the six datasets,
set against the pipeline as it was submitted.

**On the public board** (12 November 2026, notebook version 6, tier 1; [deploy](../deploy/README.md)) the default
scored 0.264, the same as the fixed cut of 20 with its weights (notebook version 4). Predicted 0.275, range 0.25 to
0.29. The gain read on the evaluation datasets did not show there; the reading that said so beforehand is CASMI 2022
transfer's molecules the ranker never saw. Of the 1,200 answers the cut by share hands on that the fixed cut lost on
the evaluation datasets, 9 are on molecules like the board's (never seen by the ranker, no reference spectrum left):
[what that submission taught](../results/evaluation/submission_2026-11-12.md).

## Tests

`pipeline/tests/test_formula_to_isomer.py` (35): the neutral-form rule on a carboxylate, a protonated amine, a
quaternary ammonium cation, a zwitterion and a dianion; labelled molecules filed under the unlabelled formula with the
labels stripped; every drop reason (unparsable, several components, silicon and arsenic, a cation without a hydrogen,
a count over the key, a radical, no carbon); the competition key equal to the archived scorer's on a tautomer pair, a
keto/enol pair, a stereo pair, charged molecules, a labelled one and rutin; the merge (the preference order, flags
OR-ed, counts the maximum, a key under two formulas, independence from the input order); an index built from a tiny
list and read back (exact match only, absent keys return nothing, merged flags, a tautomer pair as one row) and a
resumed build equal to a fresh one; the cut (`walk`: the first N with a known structure, formulas without one passed
over, the walk stopping at N) and the stage end to end on a synthetic scores table (the order with a tie broken by
the key, N = 1, 2 and 20, a short list never padded, a formula without a score unranked though it has entries, every
status, the counts, the `candidates/v1` schemas, `formulas.parquet`, and the posterior and the confidence by hand); the
posterior (the prior times the evidence, a formula without a structure at 0, only differences of `llr` counting, the
share falling along the scorer's order); `walk_share` (the stop at the first formula below the share, the first formula
always handed on, nothing visited after the stop, a threshold of 0 equal to the fixed cut, `top` still the most); the
cut by share end to end (the `below_share` status, the counts, a threshold either side of one formula's share, bad
options refused); the cut by share as the default of the stage and of `pipeline/run.py`, with the fixed cut one
formula deeper on the tiny scores; the shipped `A` and `MIN_SHARE` equal to their fit's record; scores restricted to
another list of keys refused, a scores table out
of order, with a formula twice or without its record refused; formula keys kept exactly through the scorer's membership
test, the cut's order, the lookup and the candidates (a key above 2^63, two keys that differ below float64's
precision); and the whole pipeline (`pipeline/run.py`) on a tiny spectra file and index: only formulas with a known
structure scored, each molecule's status and candidates, the excluded molecule absent, each stage run on its own from
the previous stage's directory giving the same outputs, the runner passing `--precision-decimals` to the enumerator,
no stage that runs on the test reading an answer column, and the scorer refusing a spectra file that lacks a molecule.
