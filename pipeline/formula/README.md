# pipeline/formula: the mass → formula stage

The second stage of the [refactored pipeline](../../legacy-pipeline/docs/pipeline-refactor/README.md): from a query molecule's spectra
to every molecular formula their neutral masses allow, enumerated per query and complete by construction inside its
windows. Design and decisions: [per-query formula enumeration](../docs/per-query-formula-enumeration.md).
Evidence: [pipeline/results/formula](../results/formula/README.md).

**Not wired into serving.** Nothing in `predict/`, `ranker/` or the rest of `pool/` imports this package, and the
candidate pool is still selected by mass straight out of `build/pool/pool.parquet` (`legacy-pipeline/pool/windows.py`). Predictions
are unchanged. The stage's first consumer is its own recall reading; filters on the enumerated formulas are designed
later, on the validation sets.

## What the stage does

Per molecule, with the decisions of 9 November 2026:

1. **Neutral mass per spectrum** from the adduct label the competition gives (`clean.adducts.ADDUCTS`, the arithmetic of
   the legacy `predict.search.neutral_mass`), no calibration, the labels trusted as given. A spectrum whose adduct is not an ion of
   the intact molecule is dropped and counted, as is one whose window falls outside the enumerator's range
   (0, `decompose.TABLE_MAX`]: a precursor below its adduct's own mass, or a multiply charged or multimer label whose
   neutral mass lies beyond the table (`record.json`, `counts.out_of_range`).
2. **A window around each spectrum's mass**: ±10 ppm, widened by half of the recorded precursor's last decimal (a
   label written to two decimals is only known to ±0.005 Da, about 15 ppm at 350 Da; the competition's own
   four-decimal files get 0.05 mDa, nothing). A float keeps no trailing zeros, so a label ending in zeros reads as
   fewer decimals than it was written with: the precision is therefore read per molecule, as the most decimals any of
   its spectra shows, and `--precision-decimals K` declares the input's precision outright (4 for the competition's
   files). A label without decimals is capped at ±0.05 Da. The windows are merged where they overlap: the union over
   the molecule's spectra, not a consensus, clamped to the enumerator's mass range. `--no-precision-term` gives the
   plain ±10 ppm windows.
3. **Every formula inside the windows** over C, H, N, O, P, S, F, Cl, Br and I, under the physical validity rules only:
   at least one carbon, even-electron parity (H + N + P + halogens even), and a ring-and-double-bond equivalent
   (`RDBE = C − (H + X)/2 + (N + P)/2 + 1`) that is a non-negative integer. No cap, no prior, no statistical bounds, no
   spectrum evidence, no pool lookup.

The rules are arithmetic facts about whether the atoms can form one neutral closed-shell molecule. Measured on the dev
sets they remove one tier-1 answer of 2,146 (a silicon compound, by the element set) and ten tier-2 answers of 3,172
(six permanently charged molecules drawn as cations, by parity; two arsenic, one boron and one selenium compound, by
the element set).

## Modules

| module | what it holds |
|---|---|
| `elements.py` | the element tables: monoisotopic masses, lowest valences, the halogens and the element-ratio bounds of a fragment (copies of the legacy formula scorer's, checked equal by the tests) |
| `rules.py` | `ELEMENTS` and their masses (`elements.MASS`), `parity`, `rdbe`, `valid`, `failing_rule`; the formula key (`pack_keys`, `unpack_keys`: the ten counts in one `uint64`, C in the top bits, layout `KEY_LAYOUT`, raising on overflow); Hill strings for display (`formula_strings`, `parse_formula`) |
| `decompose.py` | `enumerate_window(lo, hi, limits)`: every formula in a half-open mass window, in a fixed enumeration order. The kernel loops over I, Br, Cl, S, P, F and N with mass pruning and looks the C, H and O counts up in a 1.7-million-row table sorted by mass through a milli-Dalton index (`CHO_TABLE`, built at import), testing each combination for emptiness on the index alone; numba-compiled and cached next to the module, the same Python otherwise. `enumerate_window_masses`, `enumerate_mass`, `count_window`, `limits_for` (an element-set string or per-element caps); `reference_window`, the earlier search-tree kernel, for the tests |
| `stage.py` | the per-molecule stage (`enumerate_molecule`: `half_width` with the precision term, `merge_windows`), the table columns (`table_of`, the evidence columns in numba), the plan (`plan_parts`: large windows cut into mass slices, small molecules grouped, from `estimate_rows`), the workers that enumerate and write their own parquet parts, the CLI and `run()`; `read_formulas`, `part_files` for readers |
| `recall.py` | the acceptance reading: is the answer's formula among the molecule's rows, and if not, why |
| `enum.c` | the reference counter behind the design note's first tables (below); it applies the research report's generous bounds and is not the module's oracle |

## Run it

```sh
.venv/bin/python -I pipeline/formula/stage.py --spectra build/benchmark/tier1_queries.parquet --out build/formula/tier1 \
    --exclude legacy-pipeline/benchmark/frozen/final_slice_t1.txt            # tier 1 without the final slice
.venv/bin/python -I pipeline/formula/stage.py --spectra build/benchmark/tier2_queries.parquet --out build/formula/tier2
.venv/bin/python -I pipeline/formula/recall.py --tier 1 --stage build/formula/tier1   # writes pipeline/results/formula/recall_t1.{json,csv}
.venv/bin/python -I pipeline/formula/recall.py --tier 2 --stage build/formula/tier2
```

Options: `--ppm` (default 10), `--elements` (an element-set string such as `CHNOPS`; default the ten), `--exclude` and
`--molecules` (files of molecule ids), `--processes` (default: every CPU the process may use), `--no-precision-term`,
`--precision-decimals` (the input's precision, else inferred per molecule), `--chunk-rows` (the rows a part aims at). Tier 1's dev set runs in about 4 s and tier 2 in about 19 s on the remote's
32 cores ([results](../results/formula/README.md), "Size and cost"). The input is any file
in `test.parquet`'s schema; only `molecule_id`, `adduct` and `precursor_mz` are read.

## Scoring the enumerated formulas

The stage's first consumer after recall is the formula scorer, which ranks each molecule's formulas by its spectra.
It is its own package: [`pipeline/formula_rank/`](../formula_rank/README.md). It reads the element tables in
`elements.py` and the element order of `rules.ELEMENTS`, and its stage reads this stage's output directory (the
contract below) with the spectra file; nothing here imports it. [`pipeline/run.py`](../run.py) runs the two, and the
isomer and ranking stages after them, from one spectra file, which its first step ([`pipeline/spectra`](../spectra/README.md))
cleans once when it is raw (the competition's) and passes through when it is cleaned (the dev tiers'). `--spectra` takes
that step's directory or a cleaned file; the stage reads only `molecule_id`, `adduct` and `precursor_mz`, which the
cleaning never changes.

## The output (contract `formulas/v1`)

Under `--out`:

| file | contents |
|---|---|
| `formulas/part-NNNNN.parquet` | the table, one row per (molecule, formula), in parts the workers write themselves: `molecule_id`; `formula_key` (`uint64`, `rules.pack_keys`: the join and membership key, and the one name the formula has here; `rules.formula_strings` renders Hill strings from the counts for display); `C H N O P S F Cl Br I` (`int16`); `mass`; `rdbe` (`int16`); `ppm` (the formula's mass against the consensus mass, the median of the spectra's neutral masses); `ppm_nearest` (against the nearest spectrum's); `n_spectra` (the spectra whose window holds the formula). A part holds whole molecules, each contiguous, in `molecule_id` order, or one mass slice of a large molecule's window; parts aim at `--chunk-rows` rows (a million). Rows follow the enumerator's order, a pure function of the windows, not a sort. `stage.read_formulas(out)` reads the whole table |
| `molecules.parquet` | one row per molecule of the input, dropped spectra included: `n_spectra`, `n_dropped`, `consensus_mass`, `half_widths_da` (each spectrum's half-width), `window_lo` and `window_hi` (the merged windows), `n_formulas`, `n_parts`, `seconds` |
| `record.json` | the configuration (ppm, elements, limits, rules, the key layout, the versions), the input (the spectra file and its SHA-256, which the scoring stage checks its own spectra file against), the counts, the timing, the git commit |

A formula is absent from the table when it lies outside the molecule's windows or fails the rules; a molecule with no
row in it has its row in `molecules.parquet` with `n_formulas` 0 (every spectrum dropped, or no formula in its windows).
`record.json` is written last, so a directory without it holds no complete output.

Why a packed key and no string column: formatting a Hill string costs about 2 µs a row against 0.03 µs for the key,
and the key makes a join or a membership test one integer compare ([results](../results/formula/README.md)).
The table is deterministic: the same input and configuration give the same rows, whatever the process count or the
part size (the tests check both).

## Tests

`pipeline/tests/test_formula_stage.py` (35; 45 with `pipeline/tests/test_formula_enum.py`; the scorer's are [its own](../formula_rank/README.md#tests)): the rules on known formulas; the table kernel
against an independent brute-force search (exact), against the earlier search-tree kernel on windows up to 700 Da (exact), and against the committed research counts of
`legacy-pipeline/research_notes/Candidate molecule pool generation/out/q7_formula_space.csv` (to within that table's rounding of
its window centres); the Python fallback against the compiled kernel; known molecules inside their own windows; the
key's packing, ordering and overflow guard, and that every count below `pool.MASS_RANGE`'s top fits it; the stage's
union of windows and evidence columns; the precision term (decimals, half-widths for dimers and doubly charged ions,
a rounded label recovered); the planner (small molecules grouped, large windows sliced edge to edge); the CLI's
outputs, their determinism and their independence from the process count and the part size; spectra outside the
enumerator's range dropped and counted; the recall reading's miss attribution, under the run's own element set.
`pipeline/tests/test_formula_enum.py` covers `enum.c`. That `elements.py` equals the legacy formula scorer's tables
is checked in `pipeline/tests/test_formula_rank.py`.

## enum.c: the reference counter

`enum.c` enumerates every molecular formula whose monoisotopic mass falls in a window, under per-mass-band element
and ratio bounds (the "generous" COCONUT q99.99 limits of the [research report](../../legacy-pipeline/reports/Candidate%20molecule%20pool%20generation.md)),
even-electron parity and an integer RDBE within the band's range. It is the measurement tool behind the design note's
first tables and is kept for that provenance; the stage above does not apply its bounds.

```sh
gcc -O2 -o enum pipeline/formula/enum.c -lm
./enum window <neutral_mass> <ppm> <elemset>   # formulas within +/- ppm of that mass; elemset 10 or 6 (CHNOPS)
./enum total  <lo> <hi>      <elemset>         # every formula with mass in [lo, hi)
```

Measured counts (9 November 2026, reproduced by `pipeline/tests/test_formula_enum.py`): 348.1842 Da ±5 ppm, 26 (CHNOPS 6);
1,099.694 Da, 138,582 (CHNOPS 327); 598.363 Da, 229 (CHNOPS 37). Totals over 157–1,159 Da by band
(157–300 / 300–500 / 500–800 / 800–1,159): ten elements 375,962 / 6,793,339 / 192,438,403 / 2,028,202,015, in all
2,227,809,719; CHNOPS 56,480 / 391,686 / 3,590,876 / 19,005,051, in all 23,044,093. An independently written
enumerator behind the research report agrees to within floating-point tolerance on the ratio caps (26 against 26,
138,710 against 138,582, 332 against 327).
