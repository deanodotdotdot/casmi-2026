# Empirical chemical bounds of natural-product-like molecules, measured on this repository's data (9 November 2026)

## 1. Which elements occur, by population and mass bin?

### Takeaway
Natural-product populations are 91-99 % CHNOPS-only. Halogens are the only other common group: COCONUT 7.1 %, the test-like set (P1) 4.3 %, the temporal panel 8.9 %. B, Si, Se, As and metals together touch 0.54 % of COCONUT, 0.11 % of each dev panel and none of P1. An element set of {C, H, N, O, P, S, F, Cl, Br, I} is therefore safe. F and I must stay in: the test-like and temporal molecules carry them.

### Cited Findings

#### How every number in these notes was produced (applies to all nine questions)
- **Code and outputs.** The scripts are committed beside these notes in `scripts/bounds/` and their outputs in `out/`. The pipeline runs in this order:
  1. [build_pops.py](scripts/bounds/build_pops.py) builds the populations (log `bounds/logs/build_pops.log`).
  2. [features.py](scripts/bounds/features.py) computes the RDKit features with [common.py](scripts/bounds/common.py), which holds the featurizer, every SMARTS and the metric key.
  3. [rules.py](scripts/bounds/rules.py) holds the derived formula columns, the Seven Golden Rules and the proposed bounds.
  4. The analysis scripts:
     - [tables.py](scripts/bounds/tables.py): questions 1-6.
     - [pathways.py](scripts/bounds/pathways.py): NPClassifier pathways and the sugar check.
     - [derive_bounds.py](scripts/bounds/derive_bounds.py): the bound thresholds.
     - [bounds_eval.py](scripts/bounds/bounds_eval.py): retention and pruning.
     - [formula_space.py](scripts/bounds/formula_space.py): the numba formula enumerator.
     - [pool_pass.py](scripts/bounds/pool_pass.py): formulas of all 93 M pool rows.
     - [novelty.py](scripts/bounds/novelty.py) and [novelty_misses.py](scripts/bounds/novelty_misses.py): formula novelty.
     - [crowding.py](scripts/bounds/crowding.py): crowding per window.
     - [inspect_fail.py](scripts/bounds/inspect_fail.py) and [inspect_kf.py](scripts/bounds/inspect_kf.py): list the failing panel molecules.
     - [inspect_misc.py](scripts/bounds/inspect_misc.py): prints the COCONUT edge-case examples and the dev-cohort class counts quoted in the text.
  5. [render_notes.py](scripts/bounds/render_notes.py) and [assemble_notes.py](scripts/bounds/assemble_notes.py) copy the CSV outputs in `bounds/out/` into the tables below without hand transcription.

  All scripts were run as `/home/dean/mass-spec/.venv/bin/python -I -B` (RDKit 2026.03.3). No repository file other than these notes was changed, and nothing was committed.
- **Integrity.** The 488 final-slice molecule_ids of `benchmark/frozen/final_slice_t1.txt` were dropped from P1. Their 550 molecule_keys and InChIKey blocks were dropped from every other population before any property was computed. In COCONUT and NP67 this needed metric keys first: [build_pops.py](scripts/bounds/build_pops.py). The metric key reimplements `benchmark/scorer.py key_and_composition` and agreed on 300 of 300 tier-1 SMILES ([test_common.py](scripts/bounds/test_common.py)). The two panel files were filtered to `split == "dev"` immediately on load, and no statistic touches a confirmation row. No CASMI data and nothing under `results/benchmark/casmi2022` was read. `data/` was only parsed: the NP67 `.pt` weights were not opened.
- **The populations**, each restricted to 157-1,159 Da by RDKit `CalcExactMolWt` of the structure. That is monoisotopic, honours isotope labels and, as RDKit does, subtracts electron masses for charged species. n is after exclusions:
  - **P1, test-like: 188 molecules** (tier-1 slice `np`, Enveda NP examples, 171; `tb`, TIMS-Bench plant spike-ins, 17). 81 final-slice molecules were removed; 187 of the 188 are in COCONUT.
  - **P2, COCONUT 2.0** (`data/coconut/coconut_csv-10-2026.csv`, `canonical_smiles`): 738,794 rows. 1,440 final-slice rows and 4 rows without a metric key were removed, then one row was kept per metric key (stereoisomer rows collapsed), giving 475,520 molecules; **450,736 are in range**.
  - **P3, pool tier A: 1,103,140.** The 1,140,414 tier-A rows were reduced to 1,139,917 by final-slice keys, then by 36,771 rows out of range and 6 unparsed.
  - **P4, whole-pool sample: 1,998,663.** A per-row-group uniform sample at rate 0.0216 of the 92.6 M rows in range, after 12 final-slice rows and 591 unparsed; 98.8 % tier B.
  - **P5, absent cohort, dev part: 3,551.** Selected by its own rule for net charge 0 (C2) and Ertl NP-likeness > 0 (C5), so those two properties are fixed by construction.
  - **P6, temporal panel, dev part: 906.** Library molecules not in COCONUT, first deposited after 2024-01-01.
  - **P7, NP67 generated: 1,999,996.** 2,000,000 drawn uniformly, in proportion per shard, from the 65,884,557 in-range rows of `/home/dean/mass-spec-c3x-np67/build/c3x_np67/np67/shards` and `parsed`, minus 4 final-slice keys.
- **Formula.** The Hill formula of the RDKit molecule. H counts implicit and explicit H; isotopes count under their element; formal charge is ignored. Ratios use molecules with C >= 1; X = F + Cl + Br + I. Element shares are computed by [tables.py](scripts/bounds/tables.py) and written to [q1_elements.csv](out/q1_elements.csv). "Metal" means any metallic element, and "other" anything outside CHNOPS, F, Cl, Br, I, B, Si, Se, As and the metals.

#### Element findings
- COCONUT: 92.35 % CHNOPS-only; any halogen 7.14 % (Cl 4.82, Br 2.13, F 0.28, I 0.24); B 0.033, Si 0.073, Se 0.020, As 0.019, metal 0.390 %. The 1,758 metal-containing entries are mostly salts and complexes (for example a sodium carboxylate salt, tetrachlorostannane, cisplatin), but they include genuine natural products such as chlorophyll-type Mg porphyrins ([inspect_misc.py](scripts/bounds/inspect_misc.py) (output `bounds/logs/inspect_misc.log`)). By bin, CHNOPS-only is 94.1 / 90.4 / 92.3 / 97.8 %. Source: [q1_elements.csv](out/q1_elements.csv).
- P1 (n = 188): 95.74 % CHNOPS-only; Cl 3.19, F 0.53, I 0.53 % (a diiodothyronine), with no Br, B, Si, Se, As or metal. Source: [q1_elements.csv](out/q1_elements.csv).
- P5 dev: 98.76 % CHNOPS-only; halogen 1.13 %; As 0.113 %, which is 4 arsenic-glutathione and phytochelatin complexes ([inspect_fail.py](scripts/bounds/inspect_fail.py)). P6 dev: 90.95 %; halogen 8.94 % (F 3.20, Cl 4.30, Br 1.55, I 0.55); Si 0.110 %, one silyl ether. Source: [q1_elements.csv](out/q1_elements.csv).
- Tier A: 77.33 % CHNOPS-only; halogen 22.04 % (F 9.27, Cl 10.20); B 0.525, Si 0.362 %. The whole-pool sample: 59.01 % CHNOPS-only; halogen 39.32 % (F 20.86); B 0.865, Si 1.329 %. NP67: 87.51 % CHNOPS-only; halogen 12.37 % (F 3.79, Cl 6.51, Br 3.29, I 0.31); B, Si, Se, As and metal together 0.14 %. Source: [q1_elements.csv](out/q1_elements.csv).

#### Q1 table: element shares (% of molecules)

| pop | mass bin | n | CHNOPS only | any F/Cl/Br/I | F | Cl | Br | I | B | Si | Se | As | metal | other element |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 95.74 | 4.26 | 0.53 | 3.19 | 0.00 | 0.53 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P1 | 157-300 | 72 | 98.61 | 1.39 | 0.00 | 1.39 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P1 | 300-500 | 82 | 93.90 | 6.10 | 1.22 | 4.88 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P1 | 500-800 | 26 | 92.31 | 7.69 | 0.00 | 3.85 | 0.00 | 3.85 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P1 | 800-1159 | 8 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P2 | all | 450,736 | 92.35 | 7.14 | 0.28 | 4.82 | 2.13 | 0.24 | 0.033 | 0.073 | 0.020 | 0.019 | 0.390 | 0.001 |
| P2 | 157-300 | 78,735 | 94.12 | 5.38 | 0.29 | 3.78 | 1.37 | 0.13 | 0.081 | 0.093 | 0.066 | 0.037 | 0.264 | 0.006 |
| P2 | 300-500 | 223,360 | 90.38 | 9.36 | 0.43 | 6.34 | 2.77 | 0.29 | 0.024 | 0.068 | 0.014 | 0.017 | 0.159 | 0.000 |
| P2 | 500-800 | 93,003 | 92.33 | 6.74 | 0.08 | 4.51 | 2.12 | 0.31 | 0.014 | 0.087 | 0.005 | 0.013 | 0.854 | 0.000 |
| P2 | 800-1159 | 55,638 | 97.84 | 1.41 | 0.01 | 0.72 | 0.67 | 0.06 | 0.036 | 0.040 | 0.000 | 0.013 | 0.719 | 0.002 |
| P3 | all | 1,103,140 | 77.33 | 22.04 | 9.27 | 10.20 | 4.55 | 0.63 | 0.525 | 0.362 | 0.037 | 0.009 | 0.018 | 0.000 |
| P3 | 157-300 | 328,801 | 70.98 | 27.63 | 11.40 | 12.74 | 6.89 | 0.86 | 1.388 | 0.683 | 0.060 | 0.010 | 0.019 | 0.002 |
| P3 | 300-500 | 532,174 | 74.56 | 25.09 | 11.15 | 11.53 | 4.27 | 0.54 | 0.208 | 0.240 | 0.032 | 0.007 | 0.006 | 0.000 |
| P3 | 500-800 | 146,563 | 88.22 | 11.48 | 3.35 | 5.74 | 2.96 | 0.77 | 0.059 | 0.267 | 0.033 | 0.009 | 0.050 | 0.000 |
| P3 | 800-1159 | 95,602 | 97.81 | 2.07 | 0.63 | 0.94 | 0.51 | 0.15 | 0.030 | 0.081 | 0.000 | 0.012 | 0.031 | 0.000 |
| P4 | all | 1,998,663 | 59.01 | 39.32 | 20.86 | 16.50 | 7.44 | 1.30 | 0.865 | 1.329 | 0.094 | 0.000 | 0.000 | 0.000 |
| P4 | 157-300 | 699,794 | 69.65 | 29.01 | 15.74 | 12.21 | 3.83 | 0.38 | 0.715 | 0.967 | 0.068 | 0.000 | 0.000 | 0.000 |
| P4 | 300-500 | 998,303 | 53.26 | 45.49 | 22.92 | 19.07 | 10.31 | 1.61 | 0.627 | 1.036 | 0.088 | 0.000 | 0.000 | 0.000 |
| P4 | 500-800 | 251,161 | 49.73 | 47.18 | 28.40 | 19.97 | 7.16 | 2.56 | 1.436 | 2.901 | 0.167 | 0.000 | 0.001 | 0.000 |
| P4 | 800-1159 | 49,405 | 71.50 | 20.74 | 13.59 | 7.46 | 1.98 | 1.41 | 4.900 | 4.366 | 0.211 | 0.002 | 0.000 | 0.000 |
| P5 | all | 3,551 | 98.76 | 1.13 | 0.14 | 0.68 | 0.25 | 0.08 | 0.000 | 0.000 | 0.000 | 0.113 | 0.000 | 0.000 |
| P5 | 157-300 | 1,329 | 99.70 | 0.30 | 0.23 | 0.00 | 0.08 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P5 | 300-500 | 1,506 | 98.74 | 1.26 | 0.07 | 1.06 | 0.13 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P5 | 500-800 | 403 | 95.53 | 4.22 | 0.25 | 1.99 | 1.49 | 0.74 | 0.000 | 0.000 | 0.000 | 0.248 | 0.000 | 0.000 |
| P5 | 800-1159 | 313 | 99.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | 0.958 | 0.000 | 0.000 |
| P6 | all | 906 | 90.95 | 8.94 | 3.20 | 4.30 | 1.55 | 0.55 | 0.000 | 0.110 | 0.000 | 0.000 | 0.000 | 0.000 |
| P6 | 157-300 | 70 | 88.57 | 11.43 | 4.29 | 4.29 | 2.86 | 1.43 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P6 | 300-500 | 612 | 90.69 | 9.15 | 3.43 | 4.90 | 1.47 | 0.16 | 0.000 | 0.163 | 0.000 | 0.000 | 0.000 | 0.000 |
| P6 | 500-800 | 220 | 92.27 | 7.73 | 2.27 | 2.73 | 1.36 | 1.36 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P6 | 800-1159 | 4 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| P7 | all | 1,999,996 | 87.51 | 12.37 | 3.79 | 6.51 | 3.29 | 0.31 | 0.030 | 0.054 | 0.017 | 0.032 | 0.009 | 0.000 |
| P7 | 157-300 | 559,659 | 91.27 | 8.57 | 2.15 | 5.21 | 1.97 | 0.15 | 0.043 | 0.061 | 0.025 | 0.046 | 0.009 | 0.000 |
| P7 | 300-500 | 1,078,000 | 85.25 | 14.66 | 4.97 | 7.38 | 3.76 | 0.33 | 0.024 | 0.040 | 0.014 | 0.024 | 0.008 | 0.000 |
| P7 | 500-800 | 311,403 | 87.28 | 12.58 | 3.23 | 6.50 | 4.29 | 0.52 | 0.025 | 0.083 | 0.014 | 0.031 | 0.013 | 0.000 |
| P7 | 800-1159 | 50,934 | 95.44 | 4.39 | 0.40 | 2.60 | 1.73 | 0.23 | 0.022 | 0.086 | 0.010 | 0.055 | 0.012 | 0.000 |


### Inferences
- Allowing only C, H, N, O, P, S, F, Cl, Br and I costs 0.535 % of COCONUT (including real metal-bearing natural products such as chlorophylls), 0.946 % of tier A, 0.113 % of P5 (the arsenic complexes), 0.110 % of P6 (one synthetic silyl ether) and nothing in P1. It removes 0.141 % of NP67 (recommended table, question 6).
- The halogen profile separates the populations. NP67 carries F about 13 times more often than COCONUT (3.79 % against 0.28 %), the whole-pool sample (98.8 % tier B) 74 times more often, and the temporal panel carries it at 3.2 %. Fluorine is the clearest synthetic and generator signal (question 9).

### Gaps
- No population here measures the hidden test's element profile. P1 (n = 188) is the closest and has no Br or non-CHNOPS-halogen elements, so its zeros are weak evidence: with n = 188, an element in 1 % of test molecules would be absent from P1 with probability about 15 %.

## 2. Formula limits: quantiles and maxima of element counts and ratios per mass bin

### Takeaway
In natural-product populations the counts scale with mass, and the heteroatom ratios fall with mass. COCONUT's 99.9 % quantiles over all masses are N 12, O 28, P 3, S 4, F 1, Cl 4, Br 4 and I 1. Its H/C runs 0.46-2.40 from the 0.1 % to the 99.9 % quantile. Maxima are set by a handful of odd entries (H/C 6, O/C 7, N 21, F 17), so bounds should use a quantile, not the maximum.

### Cited Findings
- All quantiles are empirical (`numpy.quantile`, method `inverted_cdf`, so every value is observed). They are computed per population and mass bin by [tables.py](scripts/bounds/tables.py) and written to [q2_formula_quantiles.csv](out/q2_formula_quantiles.csv), which also holds the minima. For P1 (n = 188) and P6 above 800 Da (n = 4), the 0.1 % and 99.9 % quantiles are just the extremes.
- COCONUT over all bins, as q0.1 / q1 / median / q99 / q99.9 / max:
  - C 4/8/23/65/72/82; H 4/8/28/116/130/154; N 0/0/0/7/12/21; O 0/0/5/22/28/42; P 0/0/0/1/3/8; S 0/0/0/2/4/8; F 0/0/0/0/1/17; Cl 0/0/0/2/4/12; Br 0/0/0/1/4/8; I 0/0/0/0/1/6.
  - Ratios: H/C 0.46/0.62/1.29/2.00/2.40/6.00; N/C max 3.0; O/C q99.9 1.20, max 7.0; P/C q99.9 0.17, max 2.0; S/C q99.9 0.33, max 6.0; X/C q99.9 0.50, max 4.0.
  - Source: [q2_formula_quantiles.csv](out/q2_formula_quantiles.csv).
- The novel panels are tighter than COCONUT:
  - P5 maxima: N 10, P 2, S 4, F 6, Cl 4, Br 3, I 1; H/C 0.40-3.67. The 3.67 is a small phosphorylated amine.
  - P6 maxima: N 10, P 1, S 2, F 3, Cl 4, Br 2, I 2; H/C 0.61-2.43.
  - Tier A reaches F 46, Cl 18 and Br 11 (perhalogenated synthetics) and H/C 0 to 7.
  - Source: [q2_formula_quantiles.csv](out/q2_formula_quantiles.csv).
- Ratio caps fall with mass. COCONUT's 99.99 % quantile per bin (157-300 / 300-500 / 500-800 / 800-1,159 Da) is N/C 1.34 / 0.73 / 0.60 / 0.50, O/C 3.34 / 2.17 / 2.00 / 1.50 and X/C 2.0 / 1.0 / 1.14 / 0.39. This is computed on the COCONUT molecules that pass the element and neutral, single-component, closed-shell gates (n = 440,124) by [derive_bounds.py](scripts/bounds/derive_bounds.py) and written to [bounds_thresholds_q9999.json](out/bounds_thresholds_q9999.json).
- NP67's maxima are close to COCONUT's except for fluorine and sulfur: C 81 / 82, H 152 / 154, N 19 / 21, O 38 / 42, P 9 / 8, S 11 / 8, F 33 / 17, Cl 11 / 12, Br 10 / 8, I 3 / 6 ([inspect_misc.py](scripts/bounds/inspect_misc.py) (output `bounds/logs/inspect_misc.log`)).

#### Q2 table, mass bin all: q0.1% / q1% / median / q99% / q99.9% / max (X = F+Cl+Br+I; ratios over molecules with C >= 1)

| stat | P1 (n=188) | P2 (n=450,736) | P3 (n=1,103,140) | P4 (n=1,998,663) | P5 (n=3,551) | P6 (n=906) | P7 (n=1,999,996) |
|---|---|---|---|---|---|---|---|
| C | 6 / 6 / 19 / 54 / 56 / 56 | 4 / 8 / 23 / 65 / 72 / 82 | 3 / 6 / 19 / 63 / 70 / 82 | 4 / 7 / 18 / 59 / 75 / 91 | 5 / 6 / 17 / 60 / 63 / 64 | 6 / 9 / 25 / 41 / 53 / 53 | 4 / 7 / 20 / 49 / 61 / 81 |
| H | 6 / 6 / 22 / 90 / 92 / 92 | 4 / 8 / 28 / 116 / 130 / 154 | 0 / 4 / 22 / 112 / 128 / 156 | 2 / 6 / 21 / 76 / 124 / 165 | 10 / 13 / 27 / 110 / 118 / 120 | 8 / 11 / 39 / 74 / 102 / 102 | 4 / 7 / 25 / 76 / 100 / 152 |
| N | 0 / 0 / 0 / 6 / 7 / 7 | 0 / 0 / 0 / 7 / 12 / 21 | 0 / 0 / 1 / 7 / 12 / 25 | 0 / 0 / 2 / 8 / 12 / 57 | 0 / 0 / 1 / 5 / 8 / 10 | 0 / 0 / 1 / 6 / 10 / 10 | 0 / 0 / 1 / 6 / 10 / 19 |
| O | 0 / 0 / 4 / 23 / 27 / 27 | 0 / 0 / 5 / 22 / 28 / 42 | 0 / 0 / 3 / 19 / 28 / 42 | 0 / 0 / 2 / 10 / 18 / 37 | 0 / 0 / 4 / 15 / 20 / 22 | 0 / 0 / 4 / 15 / 19 / 19 | 0 / 0 / 4 / 19 / 26 / 38 |
| P | 0 / 0 / 0 / 0 / 1 / 1 | 0 / 0 / 0 / 1 / 3 / 8 | 0 / 0 / 0 / 2 / 3 / 8 | 0 / 0 / 0 / 1 / 2 / 17 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 2 / 9 |
| S | 0 / 0 / 0 / 1 / 3 / 3 | 0 / 0 / 0 / 2 / 4 / 8 | 0 / 0 / 0 / 2 / 4 / 12 | 0 / 0 / 0 / 2 / 4 / 20 | 0 / 0 / 0 / 1 / 3 / 4 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 2 / 3 / 11 |
| F | 0 / 0 / 0 / 0 / 1 / 1 | 0 / 0 / 0 / 0 / 1 / 17 | 0 / 0 / 0 / 3 / 17 / 46 | 0 / 0 / 0 / 5 / 12 / 44 | 0 / 0 / 0 / 0 / 1 / 6 | 0 / 0 / 0 / 2 / 3 / 3 | 0 / 0 / 0 / 3 / 8 / 33 |
| Cl | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 2 / 4 / 12 | 0 / 0 / 0 / 2 / 5 / 18 | 0 / 0 / 0 / 2 / 4 / 24 | 0 / 0 / 0 / 0 / 2 / 4 | 0 / 0 / 0 / 2 / 4 / 4 | 0 / 0 / 0 / 2 / 4 / 11 |
| Br | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 4 / 8 | 0 / 0 / 0 / 1 / 4 / 11 | 0 / 0 / 0 / 1 / 2 / 13 | 0 / 0 / 0 / 0 / 1 / 3 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 1 / 3 / 10 |
| I | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 1 / 6 | 0 / 0 / 0 / 0 / 1 / 7 | 0 / 0 / 0 / 1 / 2 / 8 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 1 / 3 |
| H/C | 0.55 / 0.55 / 1.21 / 2.00 / 2.33 / 2.33 | 0.46 / 0.62 / 1.29 / 2.00 / 2.40 / 6.00 | 0.07 / 0.50 / 1.25 / 2.12 / 2.60 / 7.00 | 0.30 / 0.56 / 1.17 / 2.17 / 2.56 / 19.00 | 0.60 / 0.84 / 1.70 / 2.50 / 2.80 / 3.67 | 0.61 / 0.74 / 1.58 / 2.09 / 2.43 / 2.43 | 0.43 / 0.63 / 1.28 / 2.00 / 2.43 / 9.00 |
| N/C | 0.00 / 0.00 / 0.00 / 0.62 / 0.88 / 0.88 | 0.00 / 0.00 / 0.00 / 0.38 / 0.67 / 3.00 | 0.00 / 0.00 / 0.09 / 0.50 / 0.83 / 5.00 | 0.00 / 0.00 / 0.14 / 0.50 / 0.82 / 57.00 | 0.00 / 0.00 / 0.08 / 0.40 / 0.50 / 0.67 | 0.00 / 0.00 / 0.05 / 0.39 / 0.58 / 0.58 | 0.00 / 0.00 / 0.03 / 0.40 / 0.71 / 3.00 |
| O/C | 0.00 / 0.00 / 0.25 / 0.86 / 1.00 / 1.00 | 0.00 / 0.00 / 0.20 / 0.70 / 1.20 / 7.00 | 0.00 / 0.00 / 0.18 / 0.71 / 1.33 / 9.00 | 0.00 / 0.00 / 0.13 / 0.53 / 1.00 / 14.50 | 0.00 / 0.00 / 0.22 / 1.12 / 1.57 / 1.80 | 0.00 / 0.00 / 0.17 / 0.77 / 0.91 / 0.91 | 0.00 / 0.00 / 0.21 / 0.69 / 1.08 / 11.00 |
| P/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.04 / 0.04 | 0.00 / 0.00 / 0.00 / 0.02 / 0.17 / 2.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.20 / 2.00 | 0.00 / 0.00 / 0.00 / 0.04 / 0.17 / 17.00 | 0.00 / 0.00 / 0.00 / 0.14 / 0.25 / 0.40 | 0.00 / 0.00 / 0.00 / 0.05 / 0.17 / 0.17 | 0.00 / 0.00 / 0.00 / 0.00 / 0.15 / 3.00 |
| S/C | 0.00 / 0.00 / 0.00 / 0.06 / 0.38 / 0.38 | 0.00 / 0.00 / 0.00 / 0.11 / 0.33 / 6.00 | 0.00 / 0.00 / 0.00 / 0.17 / 0.40 / 6.00 | 0.00 / 0.00 / 0.00 / 0.18 / 0.33 / 9.00 | 0.00 / 0.00 / 0.00 / 0.14 / 0.22 / 0.30 | 0.00 / 0.00 / 0.00 / 0.10 / 0.18 / 0.18 | 0.00 / 0.00 / 0.00 / 0.12 / 0.33 / 7.00 |
| X/C | 0.00 / 0.00 / 0.00 / 0.10 / 0.13 / 0.13 | 0.00 / 0.00 / 0.00 / 0.13 / 0.50 / 4.00 | 0.00 / 0.00 / 0.00 / 0.57 / 1.94 / 11.00 | 0.00 / 0.00 / 0.00 / 0.39 / 1.00 / 8.00 | 0.00 / 0.00 / 0.00 / 0.03 / 0.21 / 1.20 | 0.00 / 0.00 / 0.00 / 0.15 / 0.33 / 0.33 | 0.00 / 0.00 / 0.00 / 0.25 / 0.89 / 4.00 |

#### Q2 table, mass bin 157-300: q0.1% / q1% / median / q99% / q99.9% / max (X = F+Cl+Br+I; ratios over molecules with C >= 1)

| stat | P1 (n=72) | P2 (n=78,735) | P3 (n=328,801) | P4 (n=699,794) | P5 (n=1,329) | P6 (n=70) | P7 (n=559,659) |
|---|---|---|---|---|---|---|---|
| C | 6 / 6 / 13 / 19 / 19 / 19 | 1 / 5 / 14 / 20 / 21 / 23 | 2 / 4 / 12 / 19 / 21 / 23 | 3 / 6 / 13 / 19 / 21 / 24 | 4 / 6 / 12 / 18 / 20 / 20 | 6 / 6 / 12 / 20 / 20 / 20 | 3 / 6 / 14 / 20 / 21 / 23 |
| H | 6 / 6 / 13 / 30 / 30 / 30 | 1 / 5 / 17 / 34 / 40 / 44 | 0 / 3 / 15 / 32 / 38 / 44 | 2 / 5 / 17 / 32 / 37 / 44 | 10 / 12 / 21 / 33 / 36 / 37 | 8 / 8 / 16 / 36 / 36 / 36 | 3 / 6 / 18 / 32 / 38 / 44 |
| N | 0 / 0 / 1 / 5 / 5 / 5 | 0 / 0 / 0 / 5 / 6 / 10 | 0 / 0 / 1 / 5 / 7 / 12 | 0 / 0 / 2 / 6 / 7 / 16 | 0 / 0 / 1 / 4 / 5 / 5 | 0 / 0 / 1 / 5 / 5 / 5 | 0 / 0 / 0 / 5 / 7 / 10 |
| O | 0 / 0 / 3 / 7 / 7 / 7 | 0 / 0 / 3 / 7 / 9 / 11 | 0 / 0 / 2 / 6 / 8 / 12 | 0 / 0 / 2 / 5 / 7 / 14 | 0 / 0 / 3 / 8 / 9 / 9 | 0 / 0 / 3 / 8 / 8 / 8 | 0 / 0 / 3 / 7 / 8 / 11 |
| P | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 / 3 | 0 / 0 / 0 / 1 / 1 / 3 | 0 / 0 / 0 / 0 / 1 / 8 | 0 / 0 / 0 / 1 / 1 / 2 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 1 / 3 |
| S | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 4 / 8 | 0 / 0 / 0 / 2 / 3 / 8 | 0 / 0 / 0 / 2 / 3 / 7 | 0 / 0 / 0 / 1 / 1 / 3 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 2 / 3 / 7 |
| F | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 3 / 7 | 0 / 0 / 0 / 3 / 7 / 12 | 0 / 0 / 0 / 3 / 6 / 11 | 0 / 0 / 0 / 0 / 4 / 6 | 0 / 0 / 0 / 2 / 2 / 2 | 0 / 0 / 0 / 1 / 6 / 11 |
| Cl | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 3 / 6 | 0 / 0 / 0 / 2 / 4 / 7 | 0 / 0 / 0 / 2 / 3 / 6 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 2 / 3 / 6 |
| Br | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 2 / 3 | 0 / 0 / 0 / 1 / 2 / 3 | 0 / 0 / 0 / 1 / 1 / 3 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 2 / 3 |
| I | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 / 2 | 0 / 0 / 0 / 0 / 1 / 2 | 0 / 0 / 0 / 0 / 1 / 2 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 1 / 2 |
| H/C | 0.55 / 0.55 / 1.12 / 2.33 / 2.33 / 2.33 | 0.40 / 0.59 / 1.29 / 2.22 / 2.75 / 6.00 | 0.00 / 0.43 / 1.23 / 2.33 / 3.00 / 7.00 | 0.33 / 0.57 / 1.36 / 2.29 / 2.75 / 19.00 | 0.77 / 1.10 / 1.86 / 2.67 / 3.25 / 3.67 | 0.61 / 0.61 / 1.36 / 2.43 / 2.43 / 2.43 | 0.43 / 0.62 / 1.33 / 2.20 / 2.71 / 9.00 |
| N/C | 0.00 / 0.00 / 0.06 / 0.62 / 0.62 / 0.62 | 0.00 / 0.00 / 0.00 / 0.56 / 0.86 / 3.00 | 0.00 / 0.00 / 0.11 / 0.62 / 1.00 / 5.00 | 0.00 / 0.00 / 0.14 / 0.60 / 1.00 / 15.00 | 0.00 / 0.00 / 0.10 / 0.50 / 0.57 / 0.67 | 0.00 / 0.00 / 0.12 / 0.56 / 0.56 / 0.56 | 0.00 / 0.00 / 0.00 / 0.56 / 1.00 / 3.00 |
| O/C | 0.00 / 0.00 / 0.25 / 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.20 / 0.86 / 1.67 / 7.00 | 0.00 / 0.00 / 0.17 / 0.80 / 1.67 / 9.00 | 0.00 / 0.00 / 0.12 / 0.60 / 1.25 / 14.00 | 0.00 / 0.00 / 0.27 / 1.17 / 1.67 / 1.80 | 0.00 / 0.00 / 0.25 / 0.88 / 0.88 / 0.88 | 0.00 / 0.00 / 0.20 / 0.75 / 1.33 / 11.00 |
| P/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 / 0.29 / 2.00 | 0.00 / 0.00 / 0.00 / 0.08 / 0.25 / 2.00 | 0.00 / 0.00 / 0.00 / 0.00 / 0.25 / 8.00 | 0.00 / 0.00 / 0.00 / 0.17 / 0.33 / 0.40 | 0.00 / 0.00 / 0.00 / 0.17 / 0.17 / 0.17 | 0.00 / 0.00 / 0.00 / 0.00 / 0.20 / 3.00 |
| S/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.20 / 0.67 / 6.00 | 0.00 / 0.00 / 0.00 / 0.25 / 0.60 / 6.00 | 0.00 / 0.00 / 0.00 / 0.20 / 0.50 / 5.00 | 0.00 / 0.00 / 0.00 / 0.14 / 0.20 / 0.30 | 0.00 / 0.00 / 0.00 / 0.14 / 0.14 / 0.14 | 0.00 / 0.00 / 0.00 / 0.20 / 0.60 / 7.00 |
| X/C | 0.00 / 0.00 / 0.00 / 0.10 / 0.10 / 0.10 | 0.00 / 0.00 / 0.00 / 0.20 / 0.80 / 3.00 | 0.00 / 0.00 / 0.00 / 0.70 / 2.00 / 8.00 | 0.00 / 0.00 / 0.00 / 0.43 / 1.00 / 8.00 | 0.00 / 0.00 / 0.00 / 0.00 / 0.44 / 1.20 | 0.00 / 0.00 / 0.00 / 0.33 / 0.33 / 0.33 | 0.00 / 0.00 / 0.00 / 0.33 / 1.00 / 4.00 |

#### Q2 table, mass bin 300-500: q0.1% / q1% / median / q99% / q99.9% / max (X = F+Cl+Br+I; ratios over molecules with C >= 1)

| stat | P1 (n=82) | P2 (n=223,360) | P3 (n=532,174) | P4 (n=998,303) | P5 (n=1,506) | P6 (n=612) | P7 (n=1,078,000) |
|---|---|---|---|---|---|---|---|
| C | 8 / 8 / 21 / 30 / 30 / 30 | 8 / 12 / 22 / 31 / 33 / 38 | 6 / 10 / 19 / 30 / 33 / 40 | 7 / 10 / 19 / 30 / 35 / 40 | 7 / 9 / 19 / 31 / 33 / 33 | 9 / 12 / 24 / 31 / 32 / 32 | 7 / 11 / 21 / 31 / 33 / 37 |
| H | 10 / 10 / 26 / 48 / 48 / 48 | 5 / 10 / 26 / 52 / 62 / 72 | 1 / 7 / 23 / 50 / 62 / 72 | 3 / 8 / 22 / 43 / 56 / 72 | 10 / 15 / 29 / 54 / 58 / 60 | 9 / 12 / 40 / 58 / 60 / 60 | 4 / 10 / 26 / 50 / 58 / 72 |
| N | 0 / 0 / 0 / 7 / 7 / 7 | 0 / 0 / 1 / 6 / 8 / 12 | 0 / 0 / 2 / 7 / 8 / 18 | 0 / 0 / 3 / 7 / 9 / 25 | 0 / 0 / 1 / 5 / 6 / 7 | 0 / 0 / 1 / 6 / 7 / 7 | 0 / 0 / 1 / 6 / 8 / 12 |
| O | 1 / 1 / 5 / 11 / 11 / 11 | 0 / 0 / 4 / 11 / 14 / 18 | 0 / 0 / 3 / 10 / 13 / 18 | 0 / 0 / 3 / 7 / 10 / 19 | 0 / 0 / 4 / 12 / 14 / 14 | 0 / 0 / 4 / 11 / 12 / 12 | 0 / 0 / 4 / 11 / 13 / 18 |
| P | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 2 / 6 | 0 / 0 / 0 / 1 / 2 / 6 | 0 / 0 / 0 / 1 / 2 / 9 | 0 / 0 / 0 / 1 / 1 / 2 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 1 / 4 |
| S | 0 / 0 / 0 / 3 / 3 / 3 | 0 / 0 / 0 / 2 / 3 / 8 | 0 / 0 / 0 / 2 / 3 / 10 | 0 / 0 / 0 / 2 / 3 / 10 | 0 / 0 / 0 / 2 / 2 / 2 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 2 / 3 / 11 |
| F | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 2 / 14 | 0 / 0 / 0 / 3 / 14 / 20 | 0 / 0 / 0 / 5 / 9 / 19 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 2 / 3 / 3 | 0 / 0 / 0 / 3 / 9 / 19 |
| Cl | 0 / 0 / 0 / 2 / 2 / 2 | 0 / 0 / 0 / 2 / 4 / 10 | 0 / 0 / 0 / 2 / 5 / 10 | 0 / 0 / 0 / 2 / 4 / 11 | 0 / 0 / 0 / 1 / 3 / 4 | 0 / 0 / 0 / 2 / 4 / 4 | 0 / 0 / 0 / 2 / 4 / 9 |
| Br | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 3 / 5 | 0 / 0 / 0 / 1 / 3 / 5 | 0 / 0 / 0 / 1 / 2 / 5 | 0 / 0 / 0 / 0 / 1 / 1 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 1 / 3 / 5 |
| I | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 / 3 | 0 / 0 / 0 / 0 / 1 / 3 | 0 / 0 / 0 / 1 / 1 / 3 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 / 1 | 0 / 0 / 0 / 0 / 1 / 3 |
| H/C | 0.67 / 0.67 / 1.22 / 1.88 / 1.88 / 1.88 | 0.46 / 0.62 / 1.20 / 2.00 / 2.15 / 3.67 | 0.12 / 0.57 / 1.19 / 2.00 / 2.32 / 4.00 | 0.33 / 0.57 / 1.11 / 2.00 / 2.33 / 18.00 | 0.62 / 0.81 / 1.60 / 2.27 / 2.57 / 2.67 | 0.67 / 0.74 / 1.63 / 2.08 / 2.17 / 2.17 | 0.43 / 0.63 / 1.24 / 1.94 / 2.15 / 6.00 |
| N/C | 0.00 / 0.00 / 0.00 / 0.88 / 0.88 / 0.88 | 0.00 / 0.00 / 0.04 / 0.35 / 0.50 / 2.00 | 0.00 / 0.00 / 0.12 / 0.42 / 0.57 / 3.00 | 0.00 / 0.00 / 0.14 / 0.43 / 0.60 / 8.33 | 0.00 / 0.00 / 0.08 / 0.38 / 0.44 / 0.50 | 0.00 / 0.00 / 0.04 / 0.36 / 0.58 / 0.58 | 0.00 / 0.00 / 0.04 / 0.33 / 0.50 / 2.00 |
| O/C | 0.05 / 0.05 / 0.23 / 0.69 / 0.69 / 0.69 | 0.00 / 0.00 / 0.20 / 0.65 / 1.00 / 4.67 | 0.00 / 0.00 / 0.17 / 0.62 / 1.00 / 4.67 | 0.00 / 0.00 / 0.13 / 0.47 / 0.81 / 12.00 | 0.00 / 0.00 / 0.22 / 1.11 / 1.50 / 1.57 | 0.00 / 0.00 / 0.16 / 0.75 / 0.91 / 0.91 | 0.00 / 0.00 / 0.21 / 0.62 / 0.93 / 7.00 |
| P/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 / 0.11 / 1.00 | 0.00 / 0.00 / 0.00 / 0.04 / 0.17 / 1.00 | 0.00 / 0.00 / 0.00 / 0.03 / 0.12 / 3.00 | 0.00 / 0.00 / 0.00 / 0.11 / 0.17 / 0.29 | 0.00 / 0.00 / 0.00 / 0.05 / 0.06 / 0.06 | 0.00 / 0.00 / 0.00 / 0.00 / 0.10 / 2.00 |
| S/C | 0.00 / 0.00 / 0.00 / 0.38 / 0.38 / 0.38 | 0.00 / 0.00 / 0.00 / 0.10 / 0.22 / 2.00 | 0.00 / 0.00 / 0.00 / 0.15 / 0.27 / 2.00 | 0.00 / 0.00 / 0.00 / 0.17 / 0.27 / 9.00 | 0.00 / 0.00 / 0.00 / 0.14 / 0.22 / 0.22 | 0.00 / 0.00 / 0.00 / 0.08 / 0.18 / 0.18 | 0.00 / 0.00 / 0.00 / 0.10 / 0.20 / 2.00 |
| X/C | 0.00 / 0.00 / 0.00 / 0.09 / 0.09 / 0.09 | 0.00 / 0.00 / 0.00 / 0.13 / 0.50 / 4.00 | 0.00 / 0.00 / 0.00 / 0.36 / 1.86 / 11.00 | 0.00 / 0.00 / 0.00 / 0.36 / 0.91 / 7.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.18 / 0.25 | 0.00 / 0.00 / 0.00 / 0.15 / 0.25 / 0.25 | 0.00 / 0.00 / 0.00 / 0.25 / 0.90 / 4.00 |

#### Q2 table, mass bin 500-800: q0.1% / q1% / median / q99% / q99.9% / max (X = F+Cl+Br+I; ratios over molecules with C >= 1)

| stat | P1 (n=26) | P2 (n=93,003) | P3 (n=146,563) | P4 (n=251,161) | P5 (n=403) | P6 (n=220) | P7 (n=311,403) |
|---|---|---|---|---|---|---|---|
| C | 15 / 15 / 30 / 45 / 45 / 45 | 12 / 19 / 33 / 50 / 53 / 57 | 9 / 13 / 34 / 50 / 53 / 63 | 10 / 17 / 31 / 57 / 60 / 63 | 13 / 18 / 33 / 50 / 51 / 51 | 18 / 19 / 30 / 44 / 45 / 45 | 12 / 19 / 31 / 47 / 52 / 58 |
| H | 13 / 13 / 44 / 67 / 67 / 67 | 7 / 18 / 44 / 94 / 96 / 110 | 0 / 10 / 46 / 94 / 100 / 114 | 3 / 12 / 33 / 81 / 96 / 114 | 11 / 20 / 49 / 90 / 98 / 98 | 21 / 22 / 44 / 80 / 82 / 82 | 6 / 17 / 40 / 78 / 92 / 112 |
| N | 0 / 0 / 0 / 5 / 5 / 5 | 0 / 0 / 0 / 8 / 10 / 20 | 0 / 0 / 0 / 8 / 11 / 18 | 0 / 0 / 3 / 10 / 12 / 30 | 0 / 0 / 1 / 7 / 9 / 9 | 0 / 0 / 2 / 6 / 7 / 7 | 0 / 0 / 0 / 7 / 10 / 15 |
| O | 2 / 2 / 9 / 18 / 18 / 18 | 0 / 1 / 8 / 19 / 22 / 27 | 0 / 0 / 8 / 19 / 22 / 27 | 0 / 0 / 4 / 13 / 19 / 28 | 2 / 2 / 7 / 16 / 22 / 22 | 2 / 2 / 9 / 16 / 18 / 18 | 0 / 1 / 8 / 20 / 22 / 27 |
| P | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 3 / 7 | 0 / 0 / 0 / 1 / 3 / 8 | 0 / 0 / 0 / 1 / 3 / 17 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 2 / 6 |
| S | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 2 / 4 / 7 | 0 / 0 / 0 / 3 / 4 / 12 | 0 / 0 / 0 / 3 / 6 / 18 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 2 / 3 / 7 |
| F | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 17 | 0 / 0 / 0 / 12 / 25 / 32 | 0 / 0 / 0 / 8 / 18 / 31 | 0 / 0 / 0 / 0 / 1 / 1 | 0 / 0 / 0 / 2 / 3 / 3 | 0 / 0 / 0 / 3 / 12 / 30 |
| Cl | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 4 / 12 | 0 / 0 / 0 / 2 / 6 / 14 | 0 / 0 / 0 / 3 / 5 / 17 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 2 / 4 / 4 | 0 / 0 / 0 / 2 / 4 / 11 |
| Br | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 4 / 8 | 0 / 0 / 0 / 2 / 6 / 8 | 0 / 0 / 0 / 2 / 4 / 9 | 0 / 0 / 0 / 1 / 3 / 3 | 0 / 0 / 0 / 1 / 1 / 1 | 0 / 0 / 0 / 2 / 4 / 7 |
| I | 0 / 0 / 0 / 2 / 2 / 2 | 0 / 0 / 0 / 0 / 1 / 4 | 0 / 0 / 0 / 0 / 3 / 4 | 0 / 0 / 0 / 1 / 3 / 5 | 0 / 0 / 0 / 0 / 1 / 1 | 0 / 0 / 0 / 1 / 2 / 2 | 0 / 0 / 0 / 0 / 1 / 3 |
| H/C | 0.87 / 0.87 / 1.27 / 1.92 / 1.92 / 1.92 | 0.48 / 0.67 / 1.32 / 1.98 / 2.08 / 4.50 | 0.00 / 0.55 / 1.39 / 2.05 / 2.19 / 4.00 | 0.18 / 0.54 / 1.06 / 2.00 / 2.32 / 19.00 | 0.56 / 0.71 / 1.57 / 2.03 / 2.03 / 2.03 | 0.89 / 0.92 / 1.44 / 2.00 / 2.00 / 2.00 | 0.45 / 0.70 / 1.30 / 1.95 / 2.06 / 4.40 |
| N/C | 0.00 / 0.00 / 0.00 / 0.12 / 0.12 / 0.12 | 0.00 / 0.00 / 0.00 / 0.29 / 0.50 / 0.80 | 0.00 / 0.00 / 0.00 / 0.33 / 0.50 / 0.89 | 0.00 / 0.00 / 0.11 / 0.37 / 0.53 / 15.00 | 0.00 / 0.00 / 0.03 / 0.28 / 0.38 / 0.38 | 0.00 / 0.00 / 0.06 / 0.32 / 0.39 / 0.39 | 0.00 / 0.00 / 0.00 / 0.27 / 0.41 / 0.70 |
| O/C | 0.06 / 0.06 / 0.30 / 0.67 / 0.67 / 0.67 | 0.00 / 0.04 / 0.23 / 0.69 / 1.09 / 4.50 | 0.00 / 0.00 / 0.21 / 0.76 / 1.27 / 4.50 | 0.00 / 0.00 / 0.13 / 0.50 / 1.08 / 9.33 | 0.04 / 0.06 / 0.20 / 0.72 / 1.07 / 1.07 | 0.06 / 0.06 / 0.31 / 0.56 / 0.72 / 0.72 | 0.00 / 0.04 / 0.25 / 0.73 / 1.05 / 4.50 |
| P/C | 0.00 / 0.00 / 0.00 / 0.04 / 0.04 / 0.04 | 0.00 / 0.00 / 0.00 / 0.03 / 0.14 / 1.20 | 0.00 / 0.00 / 0.00 / 0.04 / 0.23 / 1.33 | 0.00 / 0.00 / 0.00 / 0.05 / 0.22 / 17.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.15 / 0.15 | 0.00 / 0.00 / 0.00 / 0.05 / 0.06 / 0.06 | 0.00 / 0.00 / 0.00 / 0.03 / 0.12 / 1.25 |
| S/C | 0.00 / 0.00 / 0.00 / 0.03 / 0.03 / 0.03 | 0.00 / 0.00 / 0.00 / 0.08 / 0.17 / 1.00 | 0.00 / 0.00 / 0.00 / 0.11 / 0.21 / 1.00 | 0.00 / 0.00 / 0.00 / 0.12 / 0.25 / 4.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.11 / 0.11 | 0.00 / 0.00 / 0.00 / 0.04 / 0.05 / 0.05 | 0.00 / 0.00 / 0.00 / 0.07 / 0.14 / 0.58 |
| X/C | 0.00 / 0.00 / 0.00 / 0.13 / 0.13 / 0.13 | 0.00 / 0.00 / 0.00 / 0.11 / 0.38 / 1.60 | 0.00 / 0.00 / 0.00 / 0.73 / 2.00 / 4.00 | 0.00 / 0.00 / 0.00 / 0.36 / 1.41 / 4.00 | 0.00 / 0.00 / 0.00 / 0.04 / 0.17 / 0.17 | 0.00 / 0.00 / 0.00 / 0.11 / 0.19 / 0.19 | 0.00 / 0.00 / 0.00 / 0.17 / 0.80 / 2.50 |

#### Q2 table, mass bin 800-1159: q0.1% / q1% / median / q99% / q99.9% / max (X = F+Cl+Br+I; ratios over molecules with C >= 1)

| stat | P1 (n=8) | P2 (n=55,638) | P3 (n=95,602) | P4 (n=49,405) | P5 (n=313) | P6 (n=4) | P7 (n=50,934) |
|---|---|---|---|---|---|---|---|
| C | 38 / 38 / 46 / 56 / 56 / 56 | 21 / 32 / 54 / 72 / 78 / 82 | 16 / 28 / 51 / 71 / 77 / 82 | 14 / 27 / 55 / 81 / 86 / 91 | 26 / 33 / 55 / 63 / 64 / 64 | 41 / 41 / 43 / 53 / 53 / 53 | 20 / 31 / 47 / 67 / 74 / 81 |
| H | 30 / 30 / 72 / 92 / 92 / 92 | 20 / 32 / 86 / 130 / 140 / 154 | 2 / 26 / 83 / 128 / 142 / 156 | 2 / 20 / 61 / 136 / 147 / 165 | 38 / 44 / 98 / 118 / 120 / 120 | 56 / 56 / 62 / 102 / 102 / 102 | 15 / 35 / 68 / 111 / 126 / 152 |
| N | 0 / 0 / 0 / 5 / 5 / 5 | 0 / 0 / 0 / 12 / 16 / 21 | 0 / 0 / 0 / 12 / 16 / 25 | 0 / 0 / 3 / 15 / 20 / 57 | 0 / 0 / 0 / 8 / 10 / 10 | 0 / 0 / 0 / 10 / 10 / 10 | 0 / 0 / 0 / 11 / 15 / 19 |
| O | 9 / 9 / 16 / 27 / 27 / 27 | 2 / 4 / 8 / 27 / 33 / 42 | 0 / 4 / 10 / 29 / 34 / 42 | 0 / 0 / 6 / 22 / 31 / 37 | 5 / 5 / 7 / 19 / 22 / 22 | 5 / 5 / 12 / 19 / 19 / 19 | 1 / 4 / 16 / 30 / 34 / 38 |
| P | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 3 / 8 | 0 / 0 / 0 / 3 / 3 / 8 | 0 / 0 / 0 / 2 / 4 / 16 | 0 / 0 / 0 / 2 / 2 / 2 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 4 / 9 |
| S | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 4 / 8 | 0 / 0 / 0 / 3 / 6 / 8 | 0 / 0 / 0 / 4 / 9 / 20 | 0 / 0 / 0 / 1 / 4 / 4 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 4 / 8 |
| F | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 9 | 0 / 0 / 0 / 0 / 33 / 46 | 0 / 0 / 0 / 10 / 32 / 44 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 2 / 33 |
| Cl | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 2 / 11 | 0 / 0 / 0 / 0 / 3 / 18 | 0 / 0 / 0 / 2 / 6 / 24 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 3 / 10 |
| Br | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 5 / 8 | 0 / 0 / 0 / 0 / 5 / 11 | 0 / 0 / 0 / 1 / 6 / 13 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 6 / 10 |
| I | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 6 | 0 / 0 / 0 / 0 / 3 / 7 | 0 / 0 / 0 / 1 / 4 / 8 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 / 3 |
| H/C | 0.73 / 0.73 / 1.55 / 1.70 / 1.70 / 1.70 | 0.58 / 0.76 / 1.63 / 1.96 / 2.02 / 3.33 | 0.12 / 0.71 / 1.69 / 2.02 / 2.06 / 3.33 | 0.06 / 0.51 / 1.21 / 2.00 / 2.39 / 14.00 | 0.75 / 1.10 / 1.79 / 1.96 / 1.98 / 1.98 | 1.30 / 1.30 / 1.38 / 1.92 / 1.92 / 1.92 | 0.61 / 0.84 / 1.47 / 1.95 / 2.02 / 4.75 |
| N/C | 0.00 / 0.00 / 0.00 / 0.10 / 0.10 / 0.10 | 0.00 / 0.00 / 0.00 / 0.27 / 0.40 / 1.00 | 0.00 / 0.00 / 0.00 / 0.28 / 0.42 / 0.69 | 0.00 / 0.00 / 0.05 / 0.34 / 0.50 / 57.00 | 0.00 / 0.00 / 0.00 / 0.21 / 0.29 / 0.29 | 0.00 / 0.00 / 0.00 / 0.22 / 0.22 / 0.22 | 0.00 / 0.00 / 0.00 / 0.27 / 0.36 / 0.50 |
| O/C | 0.20 / 0.20 / 0.36 / 0.66 / 0.66 / 0.66 | 0.03 / 0.07 / 0.14 / 0.68 / 0.95 / 5.00 | 0.00 / 0.07 / 0.22 / 0.76 / 0.97 / 5.00 | 0.00 / 0.00 / 0.11 / 0.60 / 1.00 / 14.50 | 0.08 / 0.08 / 0.14 / 0.56 / 0.58 / 0.58 | 0.09 / 0.09 / 0.27 / 0.46 / 0.46 / 0.46 | 0.02 / 0.07 / 0.35 / 0.81 / 1.09 / 7.50 |
| P/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.12 / 1.33 | 0.00 / 0.00 / 0.00 / 0.08 / 0.12 / 1.33 | 0.00 / 0.00 / 0.00 / 0.05 / 0.14 / 1.50 | 0.00 / 0.00 / 0.00 / 0.04 / 0.05 / 0.05 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.13 / 2.25 |
| S/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.12 / 0.67 | 0.00 / 0.00 / 0.00 / 0.08 / 0.18 / 0.73 | 0.00 / 0.00 / 0.00 / 0.11 / 0.25 / 0.71 | 0.00 / 0.00 / 0.00 / 0.03 / 0.12 / 0.12 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.06 / 0.11 / 0.32 |
| X/C | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.02 / 0.20 / 0.44 | 0.00 / 0.00 / 0.00 / 0.08 / 1.81 / 2.22 | 0.00 / 0.00 / 0.00 / 0.30 / 1.61 / 2.31 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.05 / 0.30 / 2.00 |


### Inferences
- The tails of COCONUT, and more so of tier A, are set by entries that are not plausible test molecules: perhalogenated synthetics, inorganic polyphosphates, explosive-like polynitro compounds. Natural-product bounds should therefore come from a high quantile of COCONUT after the gate bounds, not from maxima. Question 6 does exactly that.
- Real natural products do sit beyond the Kind and Fiehn common ratios, for example phytic acid C6H18O24P6 (O/C 4, P/C 1; COCONUT CNP0234211, [inspect_misc.py](scripts/bounds/inspect_misc.py) (output `bounds/logs/inspect_misc.log`)) in COCONUT and the small phospho- and sulfo-amino acids of P5 (P/C up to 0.40). Any ratio cap trades these away; questions 6 and 9 quantify the trade.

### Gaps
- Quantiles for P1 and for the sparsely populated bins of P5 and P6 (n of 8, 4 and 70) are too small to estimate a 0.1 % or 99.9 % quantile. They are reported with n but are not usable as bounds.

## 3. Unsaturation and valence-derived rules

### Takeaway
Every test-like and dev-panel molecule (P1, P5, P6) has an integer, non-negative RDBE and passes the LEWIS, SENIOR and nitrogen rules. In COCONUT 1.3 % fail, and they are charged-as-written, radical or metal-containing entries. Among net-neutral COCONUT molecules the nitrogen rule holds for 99.49 %. For a generator emitting neutral closed-shell molecules, these rules are constraints to enforce, not filters that cost recall.

### Cited Findings
- Definitions, from [rules.py](scripts/bounds/rules.py):
  - RDBE_raw = C + Si + 1 - (H + F + Cl + Br + I)/2 + (N + P + B + As)/2. This is Kind and Fiehn's equation 1, extended with B and As as trivalent, on the formula as written with charge ignored.
  - RDBE_adj = RDBE_raw + (net formal charge)/2. A positive charge raises the atom's valence by one, so a quaternary ammonium C4H12N+ goes from -0.5 to 0.
  - LEWIS: RDBE_raw is an integer, which is equivalent to H + X + N + P + B + As being even.
  - SENIOR: (i) odd-valence atoms even, (ii) sum of valences >= 2 x the largest valence, (iii) sum of valences >= 2 x (atoms - 1). Evaluated with ground valences, and with the paper's maximum valences N5, P5, S6.
  - Nitrogen rule: nominal-mass parity equals N parity. For these elements it is arithmetically equivalent to LEWIS, which the identical percentages confirm.
  - Molecules with a metal get NaN and fail.
  - Results: [tables.py](scripts/bounds/tables.py), written to [q3_rdbe_rules.csv](out/q3_rdbe_rules.csv).
- P1, P5 and P6 pass every rule (100 %), with RDBE minimum 0 and maxima 27, 36 and 23. Source: [q3_rdbe_rules.csv](out/q3_rdbe_rules.csv).
- COCONUT: RDBE_raw from -4 to 57, 99.9 % quantile 35.
  - Non-integer 1.305 %, negative 0.012 %. After charge adjustment, non-integer 0.154 % (radicals) and negative 0.006 % (hydrochloride and hydrobromide salts written as multi-component SMILES, [inspect_misc.py](scripts/bounds/inspect_misc.py) (output `bounds/logs/inspect_misc.log`)).
  - LEWIS 98.309 %, SENIOR ground 98.304 %, SENIOR max valence 98.309 %, nitrogen rule 98.309 %; 99.490 % among net-charge-0 molecules.
  - Source: [q3_rdbe_rules.csv](out/q3_rdbe_rules.csv).
- Tier A: non-integer raw 1.353 %, negative 0.063 %, LEWIS 98.629 %, nitrogen rule among net-neutral 99.910 %. NP67: non-integer 0.125 %, LEWIS 99.866 %, RDBE maximum 42. Source: [q3_rdbe_rules.csv](out/q3_rdbe_rules.csv).
- Kind and Fiehn advise against RDBE as a constraint for arbitrary formulas because hypervalent S and P make it ambiguous: "Therefore, RDBE values are of rather limited use as constraint in assigning chemically possible elemental formulas". They report 99.90 % of their test formulas below RDBE 40, and say the nitrogen rule "becomes unreliable in mass ranges higher than 500 Da" with accurate masses (20 % wrong assignments on 17,000 formulas). Source: [Kind and Fiehn 2007, PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/), read from the NCBI E-utilities XML of PMC1851972.

#### Q3 table: unsaturation and valence rules

| pop | bin | n | RDBE raw min / q0.1% / median / q99.9% / max | RDBE adj min / max | % raw non-integer | % raw < 0 | % adj non-integer | % adj < 0 | % LEWIS (even electron) | % SENIOR ground | % SENIOR max valence | % nitrogen rule | % nitrogen rule, net charge 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 0.0 / 0.0 / 9.0 / 27.0 / 27.0 | 0.0 / 27.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 157-300 | 72 | 0.0 / 0.0 / 7.0 / 13.0 / 13.0 | 0.0 / 13.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 300-500 | 82 | 4.0 / 4.0 / 9.0 / 15.0 / 15.0 | 4.0 / 15.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 500-800 | 26 | 3.0 / 3.0 / 11.0 / 21.0 / 21.0 | 3.0 / 21.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 800-1159 | 8 | 9.0 / 9.0 / 10.0 / 27.0 / 27.0 | 9.0 / 27.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P2 | all | 450,736 | -4.0 / 0.0 / 10.0 / 35.0 / 57.0 | -4.0 / 57.0 | 1.305 | 0.012 | 0.154 | 0.006 | 98.309 | 98.304 | 98.309 | 98.309 | 99.490 |
| P2 | 157-300 | 78,735 | -2.0 / 0.0 / 6.0 / 15.0 / 17.0 | -2.0 / 17.0 | 1.698 | 0.046 | 0.383 | 0.022 | 98.036 | 98.017 | 98.035 | 98.036 | 99.422 |
| P2 | 300-500 | 223,360 | -4.0 / 0.0 / 10.0 / 21.0 / 28.0 | -4.0 / 28.0 | 0.975 | 0.006 | 0.119 | 0.003 | 98.867 | 98.864 | 98.867 | 98.867 | 99.743 |
| P2 | 500-800 | 93,003 | -0.5 / 0.0 / 13.0 / 28.0 / 49.0 | 0.0 / 49.0 | 1.553 | 0.002 | 0.086 | 0.000 | 97.607 | 97.607 | 97.607 | 97.607 | 99.095 |
| P2 | 800-1159 | 55,638 | -2.0 / 1.0 / 11.0 / 39.0 / 57.0 | -2.0 / 57.0 | 1.666 | 0.002 | 0.083 | 0.002 | 97.628 | 97.626 | 97.628 | 97.628 | 99.224 |
| P3 | all | 1,103,140 | -3.0 / 0.0 / 8.0 / 33.0 / 76.0 | -2.0 / 76.0 | 1.353 | 0.063 | 0.082 | 0.008 | 98.629 | 98.610 | 98.629 | 98.629 | 99.910 |
| P3 | 157-300 | 328,801 | -2.0 / 0.0 / 6.0 / 14.0 / 19.0 | -2.0 / 19.0 | 1.403 | 0.092 | 0.132 | 0.017 | 98.577 | 98.542 | 98.576 | 98.577 | 99.864 |
| P3 | 300-500 | 532,174 | -2.0 / 0.0 / 10.0 / 21.0 / 33.0 | -2.0 / 33.0 | 1.156 | 0.041 | 0.063 | 0.002 | 98.837 | 98.826 | 98.837 | 98.837 | 99.937 |
| P3 | 500-800 | 146,563 | -3.0 / -0.5 / 11.0 / 32.0 / 62.0 | -2.0 / 62.0 | 1.995 | 0.109 | 0.059 | 0.010 | 97.957 | 97.937 | 97.957 | 97.957 | 99.906 |
| P3 | 800-1159 | 95,602 | -1.0 / 0.0 / 9.0 / 42.0 / 76.0 | -1.0 / 76.0 | 1.291 | 0.010 | 0.049 | 0.001 | 98.678 | 98.677 | 98.678 | 98.678 | 99.928 |
| P4 | all | 1,998,663 | -4.0 / 0.0 / 9.0 / 50.0 / 76.0 | -5.0 / 76.0 | 1.208 | 0.035 | 0.158 | 0.011 | 98.792 | 98.780 | 98.791 | 98.792 | 99.851 |
| P4 | 157-300 | 699,794 | -2.0 / 0.0 / 6.0 / 14.0 / 21.0 | -2.0 / 21.0 | 0.953 | 0.042 | 0.193 | 0.016 | 99.047 | 99.033 | 99.046 | 99.047 | 99.814 |
| P4 | 300-500 | 998,303 | -4.0 / 0.0 / 11.0 / 24.0 / 40.0 | -4.0 / 40.0 | 0.973 | 0.026 | 0.110 | 0.008 | 99.026 | 99.018 | 99.026 | 99.026 | 99.896 |
| P4 | 500-800 | 251,161 | -2.5 / 0.0 / 16.0 / 43.0 / 62.0 | -5.0 / 62.0 | 2.196 | 0.049 | 0.224 | 0.015 | 97.803 | 97.784 | 97.802 | 97.803 | 99.799 |
| P4 | 800-1159 | 49,405 | -3.0 / 0.0 / 23.0 / 64.0 / 76.0 | -3.0 / 76.0 | 4.542 | 0.055 | 0.281 | 0.010 | 95.458 | 95.438 | 95.458 | 95.458 | 99.728 |
| P5 | all | 3,551 | 0.0 / 0.0 / 5.0 / 28.0 / 36.0 | 0.0 / 36.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P5 | 157-300 | 1,329 | 0.0 / 0.0 / 3.0 / 11.0 / 11.0 | 0.0 / 11.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P5 | 300-500 | 1,506 | 0.0 / 0.0 / 6.0 / 19.0 / 20.0 | 0.0 / 20.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P5 | 500-800 | 403 | 1.0 / 1.0 / 9.0 / 30.0 / 30.0 | 1.0 / 30.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P5 | 800-1159 | 313 | 2.0 / 2.0 / 7.0 / 36.0 / 36.0 | 2.0 / 36.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P6 | all | 906 | 0.0 / 0.0 / 7.0 / 23.0 / 23.0 | 0.0 / 23.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P6 | 157-300 | 70 | 1.0 / 1.0 / 5.0 / 13.0 / 13.0 | 1.0 / 13.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P6 | 300-500 | 612 | 0.0 / 0.0 / 6.0 / 19.0 / 19.0 | 0.0 / 19.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P6 | 500-800 | 220 | 2.0 / 2.0 / 10.0 / 23.0 / 23.0 | 2.0 / 23.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P6 | 800-1159 | 4 | 3.0 / 3.0 / 9.0 / 20.0 / 20.0 | 3.0 / 20.0 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P7 | all | 1,999,996 | -2.0 / 0.0 / 9.0 / 28.0 / 42.0 | -2.0 / 42.0 | 0.125 | 0.010 | 0.006 | 0.007 | 99.866 | 99.859 | 99.865 | 99.866 | 99.986 |
| P7 | 157-300 | 559,659 | -2.0 / 0.0 / 6.0 / 14.0 / 18.0 | -2.0 / 18.0 | 0.171 | 0.030 | 0.011 | 0.020 | 99.820 | 99.800 | 99.820 | 99.820 | 99.981 |
| P7 | 300-500 | 1,078,000 | -1.0 / 0.0 / 9.0 / 20.0 / 30.0 | -1.0 / 30.0 | 0.093 | 0.002 | 0.004 | 0.002 | 99.899 | 99.897 | 99.899 | 99.899 | 99.988 |
| P7 | 500-800 | 311,403 | -1.0 / 1.0 / 12.0 / 27.0 / 34.0 | -1.0 / 34.0 | 0.138 | 0.001 | 0.004 | 0.001 | 99.849 | 99.849 | 99.849 | 99.849 | 99.986 |
| P7 | 800-1159 | 50,934 | 0.0 / 1.0 / 14.0 / 36.0 / 42.0 | 0.0 / 42.0 | 0.224 | 0.000 | 0.004 | 0.000 | 99.764 | 99.764 | 99.764 | 99.764 | 99.984 |


### Inferences
- For neutral, closed-shell structures, integer RDBE >= 0 holds without exception in the natural-product sets measured here. Hypervalent S and P (sulfates, phosphates) do not break it, because the ground-valence equation still balances H. The paper's warning applies to enumerating formulas from a mass, not to structures a generator emits.
- The nitrogen rule adds nothing beyond integer RDBE for C, H, N, O, P, S and the halogens (identical shares in every population). Kind and Fiehn's point that it fails at high mass is about inferring parity from accurate mass, not about structures.

### Gaps
- None for structures. For formula enumeration, the paper's mixed-valence SENIOR test (N, P and S at any valence) was implemented in its maximum-valence form. The paper's own script was not available to compare edge cases.

## 4. Charge and form: is a neutral, single-component, closed-shell bound safe?

### Takeaway
Yes. All of P1, P5 and P6 is net-neutral, single-component, closed-shell and unlabelled. P5 is neutral by construction, but P1 and P6 are not selected on charge. COCONUT is 97.81 % such, tier A 98.39 % and NP67 99.87 %. Zwitterions must be kept: 1.2-1.6 % of the test-like and panel molecules carry both charges at net 0, about half of them nitro or N-oxide pairs and half true zwitterions such as betaines and quaternary-N lipids. Permanent cations, about 1 % of COCONUT and tier A at net +1, would ionise as [M]+, which is not among the test's ten adducts.

### Cited Findings
- Definitions: net formal charge = sum of atom formal charges. A zwitterion has at least one positive and one negative atom at net 0; "only N+-O- pairs" means every charge sits in a bonded [N+]-[O-] pair. Multi-component means more than one RDKit fragment. Radical means any radical electrons; isotope means any atom with an isotope label. Computed by [tables.py](scripts/bounds/tables.py) and written to [q4_charge_form.csv](out/q4_charge_form.csv).
- P1: net 0 100 %; zwitterions 1.60 % (0.53 % nitro or N-oxide only, 1.06 % other); quaternary N+ 0.53 %. P5 (net 0 by construction): zwitterions 1.18 %. P6: net 0 100 %, zwitterions 1.21 %. None of the three is multi-component, radical or labelled. Source: [q4_charge_form.csv](out/q4_charge_form.csv).
- COCONUT: net 0 98.686 %, +1 1.179 %, -1 0.007 %, other 0.128 %. Zwitterions 2.561 % (1.198 % N+-O- only); quaternary N+ 0.938 %; multi-component 0.729 % (salts, hydrates); radical 0.207 %; isotope label 0.013 %. Neutral, single-component, closed-shell and unlabelled: 97.808 %. Source: [q4_charge_form.csv](out/q4_charge_form.csv).
- Pool SMILES are already single-component: 0.000 % multi-component in tier A and in the 2 M sample. Tier A: +1 1.211 %, radical 0.101 %, isotope 0.038 %. NP67: +1 0.114 %, radical 0.006 %, no isotopes. Source: [q4_charge_form.csv](out/q4_charge_form.csv).
- Kind and Fiehn state the rules are "for non-charged molecules" and that salts and odd-electron compounds are excluded; adducts must be neutralised before formula rules apply. Source: [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/).

#### Q4 table: charge and form (% of molecules)

| pop | bin | n | net 0 | net +1 | net -1 | net other | any charged atom | zwitterion (+ and -, net 0) | ...only N+-O- pairs (nitro, N-oxide) | ...other zwitterions | quaternary N+ | multi-component | radical | isotope label | neutral + single + closed shell + unlabelled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 100.000 | 0.000 | 0.000 | 0.000 | 1.596 | 1.596 | 0.532 | 1.064 | 0.532 | 0.000 | 0.000 | 0.000 | 100.000 |
| P1 | 157-300 | 72 | 100.000 | 0.000 | 0.000 | 0.000 | 1.389 | 1.389 | 1.389 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 |
| P1 | 300-500 | 82 | 100.000 | 0.000 | 0.000 | 0.000 | 1.220 | 1.220 | 0.000 | 1.220 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 |
| P1 | 500-800 | 26 | 100.000 | 0.000 | 0.000 | 0.000 | 3.846 | 3.846 | 0.000 | 3.846 | 3.846 | 0.000 | 0.000 | 0.000 | 100.000 |
| P1 | 800-1159 | 8 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 |
| P2 | all | 450,736 | 98.686 | 1.179 | 0.007 | 0.128 | 3.876 | 2.561 | 1.198 | 1.364 | 0.938 | 0.729 | 0.207 | 0.013 | 97.808 |
| P2 | 157-300 | 78,735 | 98.513 | 1.414 | 0.010 | 0.064 | 4.424 | 2.936 | 1.910 | 1.026 | 0.669 | 0.437 | 0.464 | 0.047 | 97.661 |
| P2 | 300-500 | 223,360 | 99.062 | 0.883 | 0.002 | 0.053 | 3.112 | 2.174 | 1.449 | 0.725 | 0.688 | 0.586 | 0.148 | 0.004 | 98.360 |
| P2 | 500-800 | 93,003 | 98.224 | 1.462 | 0.008 | 0.306 | 4.868 | 3.091 | 0.610 | 2.482 | 1.284 | 1.254 | 0.161 | 0.012 | 96.908 |
| P2 | 800-1159 | 55,638 | 98.194 | 1.556 | 0.023 | 0.226 | 4.508 | 2.701 | 0.165 | 2.536 | 1.745 | 0.834 | 0.160 | 0.000 | 97.309 |
| P3 | all | 1,103,140 | 98.512 | 1.211 | 0.067 | 0.209 | 4.164 | 2.676 | 2.047 | 0.629 | 0.998 | 0.000 | 0.101 | 0.038 | 98.385 |
| P3 | 157-300 | 328,801 | 98.572 | 1.161 | 0.138 | 0.128 | 4.901 | 3.474 | 3.074 | 0.399 | 0.674 | 0.000 | 0.167 | 0.068 | 98.356 |
| P3 | 300-500 | 532,174 | 98.747 | 1.082 | 0.021 | 0.150 | 3.598 | 2.345 | 1.993 | 0.352 | 0.790 | 0.000 | 0.075 | 0.027 | 98.654 |
| P3 | 500-800 | 146,563 | 97.480 | 1.833 | 0.074 | 0.613 | 5.161 | 2.641 | 1.102 | 1.539 | 2.020 | 0.000 | 0.074 | 0.022 | 97.394 |
| P3 | 800-1159 | 95,602 | 98.577 | 1.147 | 0.073 | 0.202 | 3.252 | 1.829 | 0.265 | 1.565 | 1.699 | 0.000 | 0.055 | 0.016 | 98.512 |
| P4 | all | 1,998,663 | 98.844 | 0.979 | 0.084 | 0.093 | 5.366 | 4.210 | 3.713 | 0.497 | 0.371 | 0.000 | 0.330 | 0.149 | 98.389 |
| P4 | 157-300 | 699,794 | 99.192 | 0.677 | 0.098 | 0.034 | 4.509 | 3.701 | 3.265 | 0.435 | 0.214 | 0.000 | 0.396 | 0.061 | 98.753 |
| P4 | 300-500 | 998,303 | 99.067 | 0.816 | 0.057 | 0.060 | 5.588 | 4.655 | 4.302 | 0.353 | 0.257 | 0.000 | 0.238 | 0.095 | 98.757 |
| P4 | 500-800 | 251,161 | 97.707 | 1.854 | 0.139 | 0.300 | 6.300 | 4.007 | 2.997 | 1.009 | 0.766 | 0.000 | 0.471 | 0.447 | 96.834 |
| P4 | 800-1159 | 49,405 | 95.203 | 4.074 | 0.154 | 0.569 | 8.279 | 3.481 | 1.797 | 1.684 | 2.894 | 0.000 | 0.563 | 0.998 | 93.701 |
| P5 | all | 3,551 | 100.000 | 0.000 | 0.000 | 0.000 | 1.183 | 1.183 | 0.676 | 0.507 | 0.535 | 0.000 | 0.000 | 0.000 | 100.000 |
| P5 | 157-300 | 1,329 | 100.000 | 0.000 | 0.000 | 0.000 | 0.527 | 0.527 | 0.376 | 0.150 | 0.226 | 0.000 | 0.000 | 0.000 | 100.000 |
| P5 | 300-500 | 1,506 | 100.000 | 0.000 | 0.000 | 0.000 | 1.394 | 1.394 | 1.129 | 0.266 | 0.266 | 0.000 | 0.000 | 0.000 | 100.000 |
| P5 | 500-800 | 403 | 100.000 | 0.000 | 0.000 | 0.000 | 2.978 | 2.978 | 0.496 | 2.481 | 2.481 | 0.000 | 0.000 | 0.000 | 100.000 |
| P5 | 800-1159 | 313 | 100.000 | 0.000 | 0.000 | 0.000 | 0.639 | 0.639 | 0.000 | 0.639 | 0.639 | 0.000 | 0.000 | 0.000 | 100.000 |
| P6 | all | 906 | 100.000 | 0.000 | 0.000 | 0.000 | 1.214 | 1.214 | 0.993 | 0.221 | 0.773 | 0.000 | 0.000 | 0.000 | 100.000 |
| P6 | 157-300 | 70 | 100.000 | 0.000 | 0.000 | 0.000 | 1.429 | 1.429 | 0.000 | 1.429 | 1.429 | 0.000 | 0.000 | 0.000 | 100.000 |
| P6 | 300-500 | 612 | 100.000 | 0.000 | 0.000 | 0.000 | 0.980 | 0.980 | 0.817 | 0.163 | 0.327 | 0.000 | 0.000 | 0.000 | 100.000 |
| P6 | 500-800 | 220 | 100.000 | 0.000 | 0.000 | 0.000 | 1.818 | 1.818 | 1.818 | 0.000 | 1.818 | 0.000 | 0.000 | 0.000 | 100.000 |
| P6 | 800-1159 | 4 | 100.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 100.000 |
| P7 | all | 1,999,996 | 99.879 | 0.114 | 0.006 | 0.001 | 1.553 | 1.432 | 1.055 | 0.377 | 1.188 | 0.000 | 0.006 | 0.000 | 99.874 |
| P7 | 157-300 | 559,659 | 99.839 | 0.150 | 0.010 | 0.001 | 1.822 | 1.661 | 1.131 | 0.529 | 1.338 | 0.000 | 0.011 | 0.000 | 99.828 |
| P7 | 300-500 | 1,078,000 | 99.910 | 0.085 | 0.004 | 0.000 | 1.551 | 1.461 | 1.136 | 0.324 | 1.248 | 0.000 | 0.004 | 0.000 | 99.906 |
| P7 | 500-800 | 311,403 | 99.863 | 0.131 | 0.004 | 0.002 | 1.204 | 1.067 | 0.767 | 0.299 | 0.855 | 0.000 | 0.004 | 0.000 | 99.859 |
| P7 | 800-1159 | 50,934 | 99.772 | 0.220 | 0.000 | 0.008 | 0.764 | 0.536 | 0.265 | 0.271 | 0.322 | 0.000 | 0.004 | 0.000 | 99.768 |


### Inferences
- The bound "net charge 0, one component, no radical, no isotope label" removes 2.19 % of COCONUT, 1.62 % of tier A and 0.13 % of NP67, and nothing from P1, P5 or P6 (question 6). A bound requiring no charged atom at all would also remove the 1.2-1.6 % zwitterions of the test-like sets (betaines, phosphocholine lipids), so it should not be used.
- Molecules entered as salts in COCONUT should be desalted to the parent before entering any pool, not removed.

### Gaps
- Whether the hidden test contains permanently charged molecules was not measurable. It is inferred only from the host's adduct list, and a quaternary ammonium could in principle appear through an unusual adduct.

## 5. Structure: size, rings, strain, hetero-hetero bonds, NP and SA scores, glycosides, pathways

### Takeaway
NP67 matches COCONUT on bulk descriptors: median NP-likeness 1.03 against 0.91, SA 3.99 against 3.87, 3 rings, Fsp3 0.50 against 0.53. It differs in strain and synthetic motifs. Relative to COCONUT it has 4.3 times more molecules with a 4-membered ring (6.84 % against 1.59 %), 2.3 times more 8-11-membered largest rings (8.15 % against 3.57 %), and many times more cyclobutene, cyclopropene, oxetane, ketene, acyl halide and C-F motifs. It has fewer macrocycles (2.62 % against 5.28 %) and essentially no nitro, azide or isonitrile groups. Sugar-bearing molecules are 9.6 % of COCONUT, 13.3 % of P1, 18.3 % of the temporal panel and 7.6 % of NP67.

### Cited Findings
- Definitions:
  - Rings are RDKit SSSR, and the largest ring is the largest SSSR ring. Fsp3 is RDKit CalcFractionCSP3.
  - Ertl NP-likeness and SA come from RDKit Contrib `NP_Score/npscorer.py` (`publicnp.model.gz`) and `SA_Score/sascorer.py`, loaded as `predict/scorers/poolprior.py` loads them.
  - Hetero-hetero and functional-group SMARTS are in `common.PATTERNS` ([common.py](scripts/bounds/common.py)). "N-O neutral single" is `[#7;+0]-[#8;+0]` (hydroxylamines, oximes, hydroxamates); nitro and N-oxide are counted separately; aromatic N-N and N-O bonds (pyrazoles, isoxazoles) are counted separately.
  - Sugar ring: pyranose `[OX2;R1]1[CX4;R1]([OX2,NX3])[CX4;R1][CX4;R1]([OX2,NX3])[CX4;R1]([OX2,NX3])[CX4;R1]1` or furanose `[OX2;R1]1[CX4;R1]([OX2,NX3])[CX4;R1][CX4;R1]([OX2,NX3])[CX4;R1]1`. A glycoside has the anomeric substituent as ether-type O (no H) or N.
  - Results: [q5_structure.csv](out/q5_structure.csv) and [q5_patterns.csv](out/q5_patterns.csv), both from [tables.py](scripts/bounds/tables.py).
- Heavy atoms (median / q99.9 / max): P1 24/77/77, COCONUT 30/83/87, tier A 25/81/89, P5 23/73/76, P6 31/67/67, NP67 26/79/86. Rings (median / q99.9 / max): COCONUT 3/17/23, NP67 3/11/22, P5 and P6 a median of 1 (48.4 % and 39.2 % acyclic: lipids, N-acyl amino acids). Source: [q5_structure.csv](out/q5_structure.csv).
- Largest ring (q99.9 / max): COCONUT 30/64, tier A 26/65, P1 29/29, P5 25/33, NP67 24/57. Share with a ring of 12 or more atoms: P1 3.72 %, COCONUT 5.28 %, tier A 2.55 %, P5 1.13 %, P6 0.55 %, NP67 2.62 %. With a 3-membered ring: COCONUT 5.26 %, NP67 5.75 %, P1 2.13 %. With a 4-membered ring: COCONUT 1.59 %, NP67 6.84 %, P5 2.56 % (mostly beta-lactams; the beta-lactam SMARTS matches 2.34 % of P5, [q5_patterns.csv](out/q5_patterns.csv)). Source: [q5_structure.csv](out/q5_structure.csv).
- Hetero-hetero bonds, COCONUT against NP67 (% of molecules): O-O 0.54 / 0.87; non-aromatic N-N 1.10 / 2.07; neutral single N-O 1.00 / 1.75; nitro 1.05 / 0.004; non-nitro N-oxide 0.22 / 1.06; S-S 0.90 / 0.56. P1 has no O-O, non-aromatic N-N or S-S bond, one neutral N-O and one nitro molecule (0.53 % each), and 2.66 % aromatic N-N. Source: [q5_structure.csv](out/q5_structure.csv).
- NP-likeness (q0.1 / median / q99.9): COCONUT -2.25 / 0.91 / 3.82, P1 -2.50 / 1.44 / 3.75, tier A -3.00 / -0.28 / 3.70, whole pool -3.04 / -0.94 / 2.78, P6 -2.43 / 0.64 / 2.89, NP67 -2.29 / 1.03 / 3.45. P5 starts at 0.00 by construction. SA (median / q99.9): COCONUT 3.87 / 8.76, NP67 3.99 / 8.04, P1 3.56 / 7.52, whole pool 2.82 / 7.21. Source: [q5_structure.csv](out/q5_structure.csv).
- Motifs rare in natural products but enriched in NP67, as P7 % against COCONUT %:
  - cyclobutene 0.51 / 0.016 (31x); alkyl C-F 1.51 / 0.076 (20x); cyclopropene 0.107 / 0.006 (19x); CF3 1.17 / 0.071 (16x); aryl C-F 2.37 / 0.21 (11x); oxetane 2.21 / 0.24 (9x);
  - acyl halide 0.139 / 0.019 (7x); ketene 0.013 / 0.002; gem-dihalide 1.56 / 0.24; sulfoxide 0.056 / 0.011; non-nitro N-oxide (5x); halogen on N, O or S 0.078 / 0.020; single N-N 1.01 / 0.31; nitroso 0.111 / 0.035; aziridine 0.224 / 0.085.
  - Depleted in NP67: nitro (0.004 against 1.05), azide, diazo, isonitrile (0), phosphate (0.52 against 1.39), and sugar rings (7.2 against 9.4 % pyranose).
  - Source: [q5_patterns.csv](out/q5_patterns.csv).
- Glycosides: the sugar-ring SMARTS matches 9.58 % of COCONUT against COCONUT's own `contains_ring_sugars` flag at 9.85 %; both are true for 9.46 %. Shares: P1 13.30 %, P5 3.44 %, P6 18.32 %, tier A 4.76 %, whole pool 0.47 %, NP67 7.63 %. Sources: [pathways.py](scripts/bounds/pathways.py), written to [q5_sugar_agreement.csv](out/q5_sugar_agreement.csv); [q5_structure.csv](out/q5_structure.csv).
- NPClassifier pathway, COCONUT's own `np_classifier_pathway`: Alkaloids 27.0, Terpenoids 23.4, Shikimates and Phenylpropanoids 17.8, Fatty acids 11.2, Polyketides 8.4, none 7.5, Amino acids and Peptides 3.7, Carbohydrates 0.9 %.
  - P1's 187 COCONUT molecules lean to alkaloids (33.7 %) and shikimates (27.3 %).
  - NP67's own file labels: Alkaloids 28.3, Terpenoids 27.4, Shikimates 14.6, Fatty acids 4.0, Polyketides 7.7, none 11.3, plus 0.93 % multi-pathway labels.
  - P5 and P6 are outside COCONUT by construction and have no labels.
  - Source: [q5_pathways.csv](out/q5_pathways.csv).

#### Q5 table A: structure quantiles (q0.1% / q1% / median / q99% / q99.9% / max), all mass bins

| pop | n | heavy atoms | rings (SSSR) | largest ring | Fsp3 | Ertl NP-likeness | SA score |
|---|---|---|---|---|---|---|---|
| P1 | 188 | 12 / 12 / 24 / 75 / 77 / max 77 | 0 / 0 / 3 / 9 / 10 / max 10 | 0 / 0 / 6 / 29 / 29 / max 29 | 0.00 / 0.00 / 0.47 / 1.00 / 1.00 | -2.50 / -1.83 / 1.44 / 3.54 / 3.75 / max 3.75 | 1.78 / 1.88 / 3.56 / 7.42 / 7.52 / max 7.52 |
| P2 | 450,736 | 9 / 12 / 30 / 77 / 83 / max 87 | 0 / 0 / 3 / 11 / 17 / max 23 | 0 / 0 / 6 / 20 / 30 / max 64 | 0.00 / 0.00 / 0.53 / 1.00 / 1.00 | -2.25 / -1.75 / 0.91 / 3.48 / 3.82 / max 4.12 | 1.42 / 1.77 / 3.87 / 7.84 / 8.76 / max 9.27 |
| P3 | 1,103,140 | 7 / 10 / 25 / 74 / 81 / max 89 | 0 / 0 / 3 / 9 / 15 / max 39 | 0 / 0 / 6 / 17 / 26 / max 65 | 0.00 / 0.00 / 0.46 / 1.00 / 1.00 | -3.00 / -2.52 / -0.28 / 3.30 / 3.70 / max 4.12 | 1.40 / 1.65 / 3.07 / 7.39 / 8.52 / max 9.27 |
| P4 | 1,998,663 | 9 / 12 / 24 / 68 / 82 / max 95 | 0 / 0 / 3 / 11 / 16 / max 49 | 0 / 0 / 6 / 8 / 20 / max 68 | 0.00 / 0.00 / 0.38 / 1.00 / 1.00 | -3.04 / -2.59 / -0.94 / 1.61 / 2.78 / max 4.05 | 1.60 / 1.80 / 2.82 / 5.68 / 7.21 / max 9.77 |
| P5 | 3,551 | 11 / 12 / 23 / 68 / 73 / max 76 | 0 / 0 / 1 / 6 / 9 / max 11 | 0 / 0 / 6 / 14 / 25 / max 33 | 0.06 / 0.13 / 0.70 / 1.00 / 1.00 | 0.00 / 0.01 / 0.62 / 2.22 / 2.90 / max 3.59 | 1.83 / 2.05 / 3.19 / 6.08 / 7.59 / max 7.96 |
| P6 | 906 | 12 / 14 / 31 / 52 / 67 / max 67 | 0 / 0 / 1 / 6 / 7 / max 7 | 0 / 0 / 6 / 7 / 27 / max 27 | 0.00 / 0.06 / 0.63 / 0.96 / 1.00 | -2.43 / -1.32 / 0.64 / 2.39 / 2.89 / max 2.89 | 1.57 / 1.90 / 3.13 / 5.43 / 6.52 / max 6.52 |
| P7 | 1,999,996 | 9 / 12 / 26 / 66 / 79 / max 86 | 0 / 0 / 3 / 8 / 11 / max 22 | 0 / 0 / 6 / 15 / 24 / max 57 | 0.00 / 0.00 / 0.50 / 1.00 / 1.00 | -2.29 / -1.75 / 1.03 / 3.11 / 3.45 / max 4.07 | 1.63 / 1.93 / 3.99 / 7.50 / 8.04 / max 9.18 |

#### Q5 table B: structure shares (% of molecules)

| pop | bin | n | acyclic | largest ring >= 12 | largest ring 8-11 | has 3-ring | has 4-ring | O-O | N-N non-aromatic | N-N aromatic | N-O neutral single | nitro | N-oxide (non-nitro) | N-O aromatic | S-S | sugar ring | glycoside |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 3.19 | 3.72 | 2.66 | 2.13 | 1.06 | 0.00 | 0.00 | 2.66 | 0.53 | 0.53 | 0.00 | 0.00 | 0.00 | 13.30 | 13.30 |
| P1 | 157-300 | 72 | 5.56 | 1.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.39 | 0.00 | 0.00 | 0.00 | 1.39 | 1.39 |
| P1 | 300-500 | 82 | 1.22 | 1.22 | 1.22 | 3.66 | 1.22 | 0.00 | 0.00 | 4.88 | 1.22 | 0.00 | 0.00 | 0.00 | 0.00 | 8.54 | 8.54 |
| P1 | 500-800 | 26 | 3.85 | 7.69 | 11.54 | 3.85 | 3.85 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 50.00 |
| P1 | 800-1159 | 8 | 0.00 | 37.50 | 12.50 | 0.00 | 0.00 | 0.00 | 0.00 | 12.50 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 50.00 |
| P2 | all | 450,736 | 11.10 | 5.28 | 3.57 | 5.26 | 1.59 | 0.54 | 1.10 | 2.29 | 1.00 | 1.05 | 0.22 | 1.24 | 0.90 | 9.58 | 9.37 |
| P2 | 157-300 | 78,735 | 10.83 | 0.63 | 2.28 | 4.45 | 1.92 | 0.46 | 1.68 | 1.50 | 1.25 | 1.66 | 0.37 | 0.73 | 0.49 | 0.96 | 0.66 |
| P2 | 300-500 | 223,360 | 2.71 | 1.64 | 3.15 | 5.26 | 1.78 | 0.51 | 1.23 | 3.61 | 0.88 | 1.29 | 0.25 | 2.12 | 0.18 | 4.38 | 4.20 |
| P2 | 500-800 | 93,003 | 11.72 | 9.87 | 4.90 | 7.02 | 1.21 | 0.61 | 0.78 | 1.11 | 1.18 | 0.49 | 0.15 | 0.30 | 1.25 | 21.36 | 21.11 |
| P2 | 800-1159 | 55,638 | 44.13 | 18.82 | 4.89 | 3.50 | 0.97 | 0.71 | 0.33 | 0.03 | 0.86 | 0.14 | 0.03 | 0.00 | 3.80 | 22.96 | 22.85 |
| P3 | all | 1,103,140 | 11.56 | 2.55 | 1.76 | 5.23 | 2.39 | 0.29 | 2.76 | 9.79 | 0.92 | 1.94 | 0.17 | 2.33 | 0.49 | 4.76 | 4.65 |
| P3 | 157-300 | 328,801 | 9.10 | 0.24 | 0.75 | 4.23 | 2.89 | 0.19 | 2.59 | 8.73 | 1.17 | 2.96 | 0.19 | 1.99 | 0.25 | 0.30 | 0.20 |
| P3 | 300-500 | 532,174 | 3.80 | 0.87 | 1.57 | 5.65 | 2.69 | 0.28 | 3.05 | 14.29 | 0.77 | 1.88 | 0.18 | 3.50 | 0.20 | 2.16 | 2.07 |
| P3 | 500-800 | 146,563 | 22.91 | 7.27 | 3.92 | 6.26 | 1.31 | 0.41 | 2.99 | 2.09 | 1.09 | 1.01 | 0.15 | 0.37 | 0.91 | 16.02 | 15.81 |
| P3 | 800-1159 | 95,602 | 45.78 | 12.62 | 2.92 | 4.72 | 0.63 | 0.46 | 1.37 | 0.13 | 0.62 | 0.22 | 0.05 | 0.02 | 2.27 | 17.31 | 17.20 |
| P4 | all | 1,998,663 | 3.62 | 0.71 | 0.61 | 5.68 | 3.48 | 0.20 | 4.25 | 14.47 | 1.78 | 3.64 | 0.12 | 2.49 | 0.14 | 0.47 | 0.44 |
| P4 | 157-300 | 699,794 | 5.84 | 0.07 | 0.45 | 6.51 | 3.82 | 0.20 | 3.52 | 11.23 | 1.81 | 3.19 | 0.12 | 2.04 | 0.10 | 0.06 | 0.04 |
| P4 | 300-500 | 998,303 | 1.47 | 0.29 | 0.47 | 4.96 | 2.80 | 0.15 | 4.51 | 17.15 | 1.58 | 4.24 | 0.11 | 3.11 | 0.10 | 0.20 | 0.17 |
| P4 | 500-800 | 251,161 | 3.07 | 2.71 | 1.30 | 6.41 | 5.07 | 0.32 | 5.35 | 14.32 | 2.39 | 2.91 | 0.15 | 1.66 | 0.28 | 1.31 | 1.25 |
| P4 | 800-1159 | 49,405 | 18.19 | 7.93 | 2.10 | 4.95 | 4.44 | 0.51 | 3.88 | 6.91 | 2.27 | 1.79 | 0.08 | 0.74 | 0.88 | 7.55 | 7.45 |
| P5 | all | 3,551 | 48.41 | 1.13 | 0.06 | 0.28 | 2.56 | 0.11 | 0.45 | 0.11 | 1.49 | 0.51 | 0.17 | 0.00 | 0.54 | 3.44 | 3.35 |
| P5 | 157-300 | 1,329 | 58.47 | 0.00 | 0.08 | 0.38 | 0.08 | 0.00 | 1.05 | 0.00 | 1.50 | 0.08 | 0.30 | 0.00 | 0.00 | 0.00 | 0.00 |
| P5 | 300-500 | 1,506 | 38.51 | 0.13 | 0.07 | 0.20 | 3.92 | 0.20 | 0.13 | 0.13 | 2.12 | 1.00 | 0.13 | 0.00 | 1.26 | 1.99 | 1.93 |
| P5 | 500-800 | 403 | 28.54 | 6.70 | 0.00 | 0.50 | 7.69 | 0.00 | 0.00 | 0.00 | 0.25 | 0.50 | 0.00 | 0.00 | 0.00 | 12.16 | 12.16 |
| P5 | 800-1159 | 313 | 78.91 | 3.51 | 0.00 | 0.00 | 0.00 | 0.32 | 0.00 | 0.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 13.74 | 13.10 |
| P6 | all | 906 | 39.18 | 0.55 | 0.11 | 0.22 | 0.44 | 0.00 | 0.11 | 2.21 | 1.32 | 0.33 | 0.66 | 0.11 | 0.00 | 18.32 | 18.21 |
| P6 | 157-300 | 70 | 21.43 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.43 | 2.86 | 2.86 | 0.00 | 0.00 | 0.00 | 0.00 | 2.86 | 2.86 |
| P6 | 300-500 | 612 | 47.71 | 0.16 | 0.16 | 0.33 | 0.65 | 0.00 | 0.00 | 2.29 | 1.47 | 0.49 | 0.33 | 0.00 | 0.00 | 15.52 | 15.52 |
| P6 | 500-800 | 220 | 21.36 | 1.36 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.82 | 0.45 | 0.00 | 1.82 | 0.45 | 0.00 | 30.45 | 30.00 |
| P6 | 800-1159 | 4 | 25.00 | 25.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 50.00 |
| P7 | all | 1,999,996 | 4.71 | 2.62 | 8.15 | 5.75 | 6.84 | 0.87 | 2.07 | 2.33 | 1.75 | 0.00 | 1.06 | 1.24 | 0.56 | 7.63 | 7.42 |
| P7 | 157-300 | 559,659 | 8.77 | 0.57 | 4.48 | 5.63 | 6.33 | 0.75 | 2.56 | 2.23 | 2.18 | 0.01 | 1.14 | 0.67 | 0.49 | 0.56 | 0.40 |
| P7 | 300-500 | 1,078,000 | 2.91 | 1.71 | 7.95 | 5.41 | 6.51 | 0.80 | 2.06 | 2.73 | 1.51 | 0.00 | 1.15 | 1.77 | 0.31 | 4.25 | 4.06 |
| P7 | 500-800 | 311,403 | 3.49 | 6.89 | 14.08 | 6.89 | 8.45 | 1.20 | 1.42 | 1.47 | 1.81 | 0.00 | 0.77 | 0.61 | 1.06 | 24.31 | 23.97 |
| P7 | 800-1159 | 50,934 | 5.63 | 18.40 | 16.45 | 7.26 | 9.63 | 1.52 | 0.99 | 0.27 | 1.84 | 0.00 | 0.27 | 0.07 | 3.68 | 54.69 | 54.33 |

#### Q5 table C: pattern prevalence (% of molecules with at least one match; ratios of P7 to P2 and P3, floored at 0.001 %)

| pattern | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P7/P2 | P7/P3 |
|---|---|---|---|---|---|---|---|---|---|
| cyclobutene | 0.000 | 0.016 | 0.012 | 0.053 | 0.028 | 0.000 | 0.510 | 31.083 | 42.646 |
| alkyl_F | 0.532 | 0.076 | 4.207 | 8.708 | 0.084 | 1.325 | 1.508 | 19.815 | 0.358 |
| cyclopropene | 0.000 | 0.006 | 0.004 | 0.022 | 0.000 | 0.000 | 0.106 | 19.192 | 26.689 |
| CF3 | 0.000 | 0.071 | 3.049 | 6.108 | 0.056 | 0.552 | 1.168 | 16.456 | 0.383 |
| aryl_F | 0.000 | 0.210 | 5.267 | 13.250 | 0.056 | 1.545 | 2.367 | 11.255 | 0.449 |
| oxetane | 0.000 | 0.243 | 0.174 | 0.295 | 0.000 | 0.000 | 2.211 | 9.110 | 12.724 |
| acyl_halide | 0.000 | 0.019 | 0.128 | 0.113 | 0.000 | 0.000 | 0.139 | 7.277 | 1.087 |
| ketene | 0.000 | 0.002 | 0.002 | 0.030 | 0.000 | 0.000 | 0.013 | 6.561 | 6.021 |
| gem_dihalide | 0.000 | 0.243 | 4.142 | 8.066 | 0.113 | 1.104 | 1.557 | 6.404 | 0.376 |
| sulfoxide | 0.000 | 0.011 | 0.122 | 0.591 | 0.000 | 0.000 | 0.056 | 5.133 | 0.459 |
| Noxide_nonnitro | 0.000 | 0.222 | 0.168 | 0.117 | 0.169 | 0.662 | 1.065 | 4.795 | 6.343 |
| sulfonyl_halide | 0.000 | 0.002 | 0.398 | 0.158 | 0.000 | 0.331 | 0.007 | 4.218 | 0.016 |
| halogen_on_NOS | 0.000 | 0.020 | 0.437 | 0.383 | 0.000 | 0.331 | 0.078 | 3.943 | 0.178 |
| phosphine | 0.000 | 0.013 | 0.084 | 0.341 | 0.000 | 0.000 | 0.046 | 3.634 | 0.548 |
| carbodiimide | 0.000 | 0.000 | 0.002 | 0.005 | 0.000 | 0.000 | 0.004 | 3.500 | 1.609 |
| hydrazine_NN_single | 0.000 | 0.311 | 0.628 | 2.160 | 0.451 | 0.000 | 1.010 | 3.244 | 1.608 |
| nitroso | 0.000 | 0.035 | 0.098 | 0.122 | 0.000 | 0.110 | 0.111 | 3.167 | 1.133 |
| aziridine | 0.000 | 0.085 | 0.096 | 0.094 | 0.000 | 0.000 | 0.224 | 2.629 | 2.335 |
| azetidine | 0.000 | 0.511 | 0.913 | 1.283 | 2.337 | 0.110 | 1.228 | 2.402 | 1.346 |
| P_N | 0.000 | 0.042 | 0.132 | 0.210 | 0.000 | 0.000 | 0.097 | 2.294 | 0.739 |
| alkyl_Br | 0.000 | 0.370 | 0.754 | 0.832 | 0.056 | 0.000 | 0.817 | 2.208 | 1.083 |
| isocyanate | 0.000 | 0.005 | 0.073 | 0.074 | 0.000 | 0.000 | 0.010 | 2.103 | 0.134 |
| alkyl_Cl | 0.000 | 0.747 | 1.286 | 1.465 | 0.113 | 0.883 | 1.497 | 2.003 | 1.165 |
| orthoester | 0.000 | 0.200 | 0.114 | 0.066 | 0.028 | 0.000 | 0.380 | 1.895 | 3.316 |
| sulfonium | 0.532 | 0.145 | 0.151 | 0.047 | 0.000 | 0.110 | 0.273 | 1.885 | 1.813 |
| NN_nonarom | 0.000 | 1.102 | 2.762 | 4.255 | 0.451 | 0.110 | 2.074 | 1.881 | 0.751 |
| vinyl_halide | 0.000 | 0.416 | 0.379 | 0.635 | 0.056 | 0.552 | 0.766 | 1.840 | 2.022 |
| thiirane | 0.000 | 0.005 | 0.004 | 0.013 | 0.000 | 0.000 | 0.010 | 1.812 | 2.476 |
| azo | 0.000 | 0.123 | 0.582 | 0.262 | 0.000 | 0.000 | 0.222 | 1.810 | 0.382 |
| allene | 0.000 | 0.083 | 0.042 | 0.085 | 0.000 | 0.221 | 0.146 | 1.764 | 3.526 |
| NO_neutral_single | 0.532 | 1.002 | 0.919 | 1.779 | 1.493 | 1.325 | 1.755 | 1.751 | 1.909 |
| hemiaminal | 1.064 | 0.634 | 0.367 | 0.331 | 0.000 | 0.331 | 1.057 | 1.667 | 2.880 |
| thioketone | 0.000 | 0.503 | 1.085 | 1.727 | 0.000 | 0.000 | 0.803 | 1.597 | 0.740 |
| OO | 0.000 | 0.544 | 0.287 | 0.197 | 0.113 | 0.000 | 0.866 | 1.592 | 3.021 |
| aminal | 0.000 | 1.368 | 0.838 | 0.969 | 0.000 | 0.000 | 2.134 | 1.560 | 2.547 |
| nitrile | 0.532 | 0.845 | 2.254 | 5.128 | 0.056 | 1.876 | 1.302 | 1.541 | 0.578 |
| thioamide | 0.000 | 0.484 | 1.049 | 1.631 | 0.000 | 0.000 | 0.731 | 1.511 | 0.697 |
| aryl_I | 0.532 | 0.148 | 0.515 | 0.953 | 0.084 | 0.552 | 0.224 | 1.508 | 0.435 |
| dithioacetal | 0.000 | 0.047 | 0.059 | 0.080 | 0.000 | 0.000 | 0.066 | 1.399 | 1.132 |
| beta_lactam | 0.000 | 0.141 | 0.179 | 0.218 | 2.337 | 0.110 | 0.194 | 1.380 | 1.087 |
| aryl_Br | 0.000 | 1.614 | 3.732 | 6.542 | 0.169 | 1.545 | 2.181 | 1.352 | 0.584 |
| thiol | 0.000 | 0.160 | 0.353 | 0.547 | 5.125 | 0.442 | 0.210 | 1.316 | 0.596 |
| NN_any | 2.660 | 3.310 | 12.218 | 18.206 | 0.563 | 2.318 | 4.317 | 1.304 | 0.353 |
| quat_ammonium | 0.532 | 0.938 | 0.998 | 0.371 | 0.535 | 0.773 | 1.188 | 1.267 | 1.191 |
| aryl_Cl | 3.191 | 3.700 | 8.436 | 14.722 | 0.563 | 3.532 | 4.639 | 1.254 | 0.550 |
| NO_nonarom | 1.064 | 2.315 | 3.102 | 5.644 | 2.168 | 2.318 | 2.895 | 1.251 | 0.933 |
| furanose | 0.000 | 0.728 | 0.339 | 0.055 | 0.000 | 1.987 | 0.896 | 1.231 | 2.639 |
| furanose_glycosidic | 0.000 | 0.678 | 0.313 | 0.048 | 0.000 | 1.876 | 0.798 | 1.176 | 2.546 |
| NO_any | 1.064 | 3.527 | 5.401 | 8.041 | 2.168 | 2.428 | 4.102 | 1.163 | 0.759 |
| phosphonate | 0.000 | 0.093 | 0.148 | 0.262 | 0.676 | 0.000 | 0.100 | 1.080 | 0.679 |
| NN_arom | 2.660 | 2.286 | 9.787 | 14.468 | 0.113 | 2.208 | 2.333 | 1.021 | 0.238 |
| NO_arom | 0.000 | 1.241 | 2.330 | 2.494 | 0.000 | 0.110 | 1.236 | 0.995 | 0.530 |
| sulfate_ester | 0.000 | 0.639 | 0.377 | 0.062 | 0.253 | 0.221 | 0.613 | 0.960 | 1.627 |
| isothiocyanate | 0.000 | 0.047 | 0.066 | 0.024 | 0.000 | 0.000 | 0.045 | 0.955 | 0.676 |
| epoxide | 2.128 | 3.286 | 1.903 | 0.288 | 0.084 | 0.110 | 3.079 | 0.937 | 1.618 |
| thioaminal | 0.000 | 0.409 | 0.391 | 0.425 | 2.366 | 0.110 | 0.383 | 0.936 | 0.980 |
| sulfonic_acid | 0.000 | 0.891 | 1.106 | 0.380 | 1.690 | 0.662 | 0.828 | 0.929 | 0.748 |
| NplusOminus | 0.532 | 1.264 | 2.099 | 3.755 | 0.676 | 0.993 | 1.068 | 0.845 | 0.509 |
| sulfone | 0.532 | 0.288 | 1.179 | 2.223 | 0.056 | 0.110 | 0.240 | 0.831 | 0.203 |
| pyranose | 13.298 | 9.363 | 4.651 | 0.428 | 3.436 | 18.212 | 7.180 | 0.767 | 1.544 |
| pyranose_glycosidic | 13.298 | 9.192 | 4.559 | 0.403 | 3.351 | 18.212 | 7.042 | 0.766 | 1.545 |
| sulfonamide | 0.532 | 1.538 | 4.159 | 7.538 | 0.028 | 0.993 | 1.125 | 0.732 | 0.271 |
| SS | 0.000 | 0.900 | 0.487 | 0.141 | 0.535 | 0.000 | 0.564 | 0.627 | 1.158 |
| phosphonium | 0.000 | 0.007 | 0.036 | 0.055 | 0.000 | 0.000 | 0.003 | 0.391 | 0.073 |
| phosphate | 0.532 | 1.394 | 4.820 | 0.414 | 11.771 | 11.038 | 0.521 | 0.374 | 0.108 |
| diazo | 0.000 | 0.008 | 0.008 | 0.020 | 0.000 | 0.000 | 0.000 | 0.006 | 0.006 |
| azide | 0.000 | 0.011 | 0.051 | 0.203 | 0.000 | 0.000 | 0.000 | 0.004 | 0.001 |
| nitro | 0.532 | 1.047 | 1.940 | 3.644 | 0.507 | 0.331 | 0.004 | 0.004 | 0.002 |
| isonitrile | 0.000 | 0.054 | 0.032 | 0.210 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

#### Q5 table D: NPClassifier pathway (% of molecules)

| pathway | P2 COCONUT (n=450,736) | P1 in COCONUT (n=187 of 188) | P3 in COCONUT (n=447,067 of 1,103,140) | P4 in COCONUT (n=9,704 of 1,998,663) | P7 NP67 file label (n=1,999,996) |
|---|---|---|---|---|---|
| Alkaloids | 27.03 | 33.69 | 26.94 | 28.10 | 28.31 |
| Terpenoids | 23.43 | 16.04 | 23.45 | 23.33 | 27.39 |
| Shikimates and Phenylpropanoids | 17.76 | 27.27 | 17.82 | 17.13 | 14.63 |
| Fatty acids | 11.24 | 3.74 | 11.29 | 10.68 | 4.03 |
| Polyketides | 8.44 | 10.70 | 8.47 | 8.39 | 7.75 |
| (none) | 7.47 | 0.00 | 7.46 | 7.43 | 11.32 |
| Amino acids and Peptides | 3.70 | 6.95 | 3.65 | 3.92 | 2.48 |
| Carbohydrates | 0.93 | 1.60 | 0.92 | 1.03 | 0.72 |
| Alkaloids|Amino acids and Peptides | 0.00 | 0.00 | 0.00 | 0.00 | 0.90 |
| Alkaloids|Amino acids and Peptides|Carbohydrates | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Alkaloids|Fatty acids | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 |
| Alkaloids|Carbohydrates | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| Alkaloids|Amino acids and Peptides|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Alkaloids|Amino acids and Peptides|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| Alkaloids|Amino acids and Peptides|Polyketides | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Alkaloids|Amino acids and Peptides|Fatty acids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Alkaloids|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 |
| Alkaloids|Polyketides | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 |
| Amino acids and Peptides|Fatty acids | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| Amino acids and Peptides|Fatty acids|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Amino acids and Peptides|Polyketides | 0.00 | 0.00 | 0.00 | 0.00 | 0.22 |
| Alkaloids|Polyketides|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Alkaloids|Shikimates and Phenylpropanoids|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Alkaloids|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.73 |
| Amino acids and Peptides|Carbohydrates | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Amino acids and Peptides|Carbohydrates|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Amino acids and Peptides|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| Amino acids and Peptides|Shikimates and Phenylpropanoids|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Amino acids and Peptides|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.13 |
| Amino acids and Peptides|Polyketides|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Amino acids and Peptides|Polyketides|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Carbohydrates|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Carbohydrates|Polyketides | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Carbohydrates|Fatty acids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Fatty acids|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Fatty acids|Polyketides | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 |
| Carbohydrates|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Fatty acids|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 |
| Polyketides|Shikimates and Phenylpropanoids|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Polyketides|Shikimates and Phenylpropanoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 |
| Polyketides|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.51 |
| Shikimates and Phenylpropanoids|Terpenoids | 0.00 | 0.00 | 0.00 | 0.00 | 0.14 |

#### Q5 table E: sugar-ring SMARTS against COCONUT's own annotations (% of COCONUT molecules)

| coconut_flag | pct_flag | pct_smarts_sugar | pct_smarts_glycoside | pct_flag_and_smarts_sugar | pct_flag_not_smarts | pct_smarts_not_flag |
|---|---|---|---|---|---|---|
| contains_ring_sugars | 9.85 | 9.58 | 9.37 | 9.46 | 0.39 | 0.12 |
| contains_sugar | 9.75 | 9.58 | 9.37 | 9.11 | 0.64 | 0.47 |
| np_classifier_is_glycoside | 12.12 | 9.58 | 9.37 | 9.58 | 2.54 | 0.00 |


### Inferences
- What separates NP67 from natural products is the presence of a motif (any 4-membered carbocycle, cyclobutene, oxetane, C-F), not counts or formula. Count caps at COCONUT's tails barely touch it (question 9).
- Several of these motifs also occur in real natural products at 0.2-1.6 %: oxetane (taxanes), cyclobutanes, aziridines, N-oxides. A hard ban would cost real recall, so they belong in a learned or soft prior, not a hard bound.
- NP67's under-representation of fatty acids (4.0 % against 11.2 %) and of acyclic molecules (4.7 % against 11.1 %) matters: the novel panels are 39-48 % acyclic. The absent cohort's dev rows are classed as 1,061 lipid or fatty acyl and 416 N-acyl amino acid or amide conjugate of 3,551 (the cohort's own `chem_class` column, printed by [inspect_misc.py](scripts/bounds/inspect_misc.py) (output `bounds/logs/inspect_misc.log`)). An NP67-like generator is weakest where the absent cohort is densest.

### Gaps
- The NP67 pathway labels come from the NP67 authors' file, not from a classifier run here, so the version and settings may differ from COCONUT's.
- The sugar SMARTS misses 3- and 4-deoxy sugars and C-glycosides.
- No pathway exists for P5 and P6, which are absent from COCONUT by construction.

## 6. Published rule sets (Seven Golden Rules) and the proposed bound table, each with retention

### Takeaway
- Kind and Fiehn's limits were verified at the source. Applied as published (rules 1, 2, 4, 5, 6, common ranges) they keep 99.47 % of P1, 97.88 % of COCONUT, 99.32 % of P5, 99.45 % of P6 and 99.37 % of NP67.
- Their losses on real novel molecules are iodinated compounds, which are outside the rules' element set, and small phosphorylated or sulfonated metabolites with P/C above 0.3.
- The proposed table derives every threshold from COCONUT alone, at two levels:
  - generous (99.99 % quantile per mass bin) keeps 99.47 % of P1, 99.83 % of P5, 99.56 % of P6 and 97.51 % of COCONUT;
  - tight (99.9 %) keeps 98.94 %, 97.18 %, 97.79 % and 96.07 %.

### Cited Findings
- **Seven Golden Rules, verified in the PMC full text (BMC Bioinformatics 8:105, PMC1851972).** Retrieved as XML from NCBI E-utilities, because the BMC and Springer pages redirect to a cookie wall and the PMC page shows a reCAPTCHA; tables parsed by [parse_paper.py](scripts/bounds/parse_paper.py). Source: [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/), via [efetch XML](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=1851972&retmode=xml).
  - **Table 1, maximum counts by mass range.** Rule 1 takes the higher of the two libraries for each element ("For each element, the higher count was taken").

    | mass range | library | C | H | N | O | P | S | F | Cl | Br | Si |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | < 500 Da | DNP | 29 | 72 | 10 | 18 | 4 | 7 | 15 | 8 | 5 | – |
    | < 500 Da | Wiley | 39 | 72 | 20 | 20 | 9 | 10 | 16 | 10 | 4 | 8 |
    | < 1,000 Da | DNP | 66 | 126 | 25 | 27 | 6 | 8 | 16 | 11 | 8 | – |
    | < 1,000 Da | Wiley | 78 | 126 | 20 | 27 | 9 | 14 | 34 | 12 | 8 | 14 |
    | < 2,000 Da | DNP | 115 | 236 | 32 | 63 | 6 | 8 | 16 | 11 | 8 | – |
    | < 2,000 Da | Wiley | 156 | 180 | 20 | 40 | 9 | 14 | 48 | 12 | 10 | 15 |
    | < 3,000 Da | DNP | 162 | 208 | 48 | 78 | 6 | 9 | 16 | 11 | 8 | – |

  - **Rule 2 (LEWIS and SENIOR).** SENIOR (i) the sum of valences or the number of odd-valence atoms is even; (ii) the sum of valences is at least twice the maximum valence; (iii) the sum of valences is at least twice the number of atoms minus 1. The rules are tested "by allowing maximum valence states for each element"; Table 4 uses vN = 5, vS = 6, vP = 5.
  - **Table 2, element ratios.** Common range covers 99.7 %, extended 99.99 %, of 45,000 Wiley formulas, 30-1,500 Da:
    - H/C 0.2-3.1 (extended 0.1-6); F/C 0-1.5 (0-6); Cl/C 0-0.8 (0-2); Br/C 0-0.8 (0-2);
    - N/C 0-1.3 (0-4); O/C 0-1.2 (0-3); P/C 0-0.3 (0-2); S/C 0-0.8 (0-3); Si/C 0-0.5 (0-1).
  - **Table 3, multiple-element counts below 2,000 Da.**
    - N, O, P, S all > 1: N < 10, O < 20, P < 4, S < 3.
    - N, O, P all > 3: N < 11, O < 22, P < 6.
    - O, P, S all > 1: O < 14, P < 3, S < 3.
    - P, S, N all > 1: P < 3, S < 3, N < 4.
    - N, O, S all > 6: N < 19, O < 14, S < 8.
  - **Rules 3 and 7, and the element set.** Rule 3 is an isotope-pattern filter and rule 7 is a TMS check for silylated GC-MS samples; neither is a formula limit. The rules are "limited to elements C, H, N, S, O, P, F, Cl, Br and Si".
- **Retention of the Seven Golden Rules** (rules 1, 2, 4, 5, 6 implemented exactly as above in [rules.py](scripts/bounds/rules.py) `kf_rules`; molecules outside the rules' element set fail). Source: [q6_kf_retention.csv](out/q6_kf_retention.csv).

  | population | common ranges | extended ranges |
  |---|---|---|
  | P1 | 99.468 | 99.468 |
  | COCONUT | 97.876 | 97.985 |
  | tier A | 97.039 | 97.333 |
  | whole pool | 96.515 | 96.634 |
  | P5 | 99.324 | 99.803 |
  | P6 | 99.448 | 99.448 |
  | NP67 | 99.369 | 99.465 |

- **Which molecules the Seven Golden Rules reject** (common ranges, [inspect_kf.py](scripts/bounds/inspect_kf.py)):
  - P1: 3,5-diiodothyronine (iodine).
  - P6: five iodinated synthetics.
  - P5: 17 small phosphorylated amino acids and amino-sugar phosphates or sulfonates with P/C > 0.3 (for example C6H14NO8P), 4 arsenic complexes and 3 iodinated stilbenoids.
- **How the proposed bounds were derived.** Every threshold comes from COCONUT only, so the other populations are out-of-sample checks ([derive_bounds.py](scripts/bounds/derive_bounds.py), written to [bounds_thresholds_q9999.json](out/bounds_thresholds_q9999.json) and [bounds_thresholds_q999.json](out/bounds_thresholds_q999.json)).
  - Two gates are applied first: the element set, and net charge 0, one component, no radical, no isotope label.
  - On the 440,124 COCONUT molecules with carbon that pass both gates, each count, ratio, RDBE and C bound is the empirical 99.99 % quantile (generous) or 99.9 % quantile (tight) per mass bin. H/C and minimum C use the lower 0.01 % or 0.1 % quantile.
  - Per-molecule structure counts are capped at the same quantile over all bins.
  - A functional group from a fixed candidate list is forbidden when COCONUT carries it in fewer than 1 in 10,000 molecules (generous: carbodiimide, cyclopropene, diazo, isocyanate, ketene, phosphonium, sulfonyl halide, thiirane) or 1 in 1,000 (tight: 20 groups, adding CF3, P-N, acyl halide, allene, azide, aziridine, dithioacetal, halogen on N, O or S, isonitrile, isothiocyanate, nitroso and phosphine).
  - Soft bounds, reported but not hard: NP-likeness >= COCONUT's 0.1 % or 1 % quantile (-2.26 or -1.76) and SA <= its 99.9 % or 99 % quantile (8.76 or 7.84).
- **Retention of all hard bounds together**, overall ([bounds_eval.py](scripts/bounds/bounds_eval.py), written to [q9_retention_q9999.csv](out/q9_retention_q9999.csv) and [q9_retention_q999.csv](out/q9_retention_q999.csv)).

  | population | generous | tight |
  |---|---|---|
  | P1 | 99.468 | 98.936 |
  | COCONUT | 97.513 | 96.066 |
  | tier A | 96.361 | 91.206 |
  | whole pool | 94.605 | 82.942 |
  | P5 | 99.831 | 97.184 |
  | P6 | 99.558 | 97.792 |
  | NP67 | 99.330 | 95.881 |

- **Out-of-sample failures of the generous bounds** ([inspect_fail.py](scripts/bounds/inspect_fail.py)):
  - P1: famotidine, C8H15N7O2S3, with N/C 0.875 against a cap of 0.73 at 300-500 Da.
  - P5: 4 arsenic complexes (element set) and 2 phospho-sulfonated amines with H/C 2.57-2.67 against a cap of 2.5.
  - P6: 3 aryl fluorosulfates (SuFEx; the sulfonyl-halide ban) and 1 silyl ether (element set).

#### Q6 table A: Seven Golden Rules retention (% passing)

| pop | bin | n | in rule element set | rule 1 counts | rule 2 LEWIS+SENIOR | rule 4 H/C common | rule 4 H/C extended | rule 5 ratios common | rule 5 ratios extended | rule 6 HNOPS | rules 1,2,4,5,6 common | rules 1,2,4,5,6 extended |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 99.468 | 99.468 | 99.468 | 99.468 | 99.468 | 99.468 | 99.468 | 99.468 | 99.468 | 99.468 |
| P1 | 157-300 | 72 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 300-500 | 82 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 500-800 | 26 | 96.154 | 96.154 | 96.154 | 96.154 | 96.154 | 96.154 | 96.154 | 96.154 | 96.154 | 96.154 |
| P1 | 800-1159 | 8 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P2 | all | 450,736 | 99.300 | 99.269 | 98.036 | 99.283 | 99.291 | 99.178 | 99.291 | 99.294 | 97.876 | 97.985 |
| P2 | 157-300 | 78,735 | 99.414 | 99.414 | 97.742 | 99.350 | 99.380 | 98.984 | 99.383 | 99.414 | 97.305 | 97.695 |
| P2 | 300-500 | 223,360 | 99.497 | 99.497 | 98.570 | 99.490 | 99.493 | 99.440 | 99.493 | 99.495 | 98.508 | 98.562 |
| P2 | 500-800 | 93,003 | 98.803 | 98.803 | 97.288 | 98.797 | 98.798 | 98.733 | 98.797 | 98.797 | 97.214 | 97.270 |
| P2 | 800-1159 | 55,638 | 99.177 | 98.923 | 97.556 | 99.173 | 99.177 | 99.143 | 99.173 | 99.144 | 97.257 | 97.272 |
| P3 | all | 1,103,140 | 98.781 | 98.734 | 97.493 | 98.608 | 98.680 | 98.419 | 98.767 | 98.772 | 97.039 | 97.333 |
| P3 | 157-300 | 328,801 | 97.669 | 97.669 | 96.394 | 97.453 | 97.534 | 97.096 | 97.632 | 97.669 | 95.731 | 96.236 |
| P3 | 300-500 | 532,174 | 99.206 | 99.178 | 98.087 | 99.073 | 99.134 | 98.972 | 99.203 | 99.201 | 97.807 | 97.990 |
| P3 | 500-800 | 146,563 | 99.084 | 99.082 | 97.138 | 98.831 | 98.940 | 98.617 | 99.072 | 99.066 | 96.612 | 96.966 |
| P3 | 800-1159 | 95,602 | 99.776 | 99.393 | 98.507 | 99.655 | 99.694 | 99.588 | 99.771 | 99.719 | 97.918 | 98.014 |
| P4 | all | 1,998,663 | 97.760 | 97.750 | 96.686 | 97.701 | 97.734 | 97.629 | 97.752 | 97.746 | 96.515 | 96.634 |
| P4 | 157-300 | 699,794 | 98.840 | 98.840 | 98.025 | 98.774 | 98.816 | 98.628 | 98.825 | 98.840 | 97.795 | 97.991 |
| P4 | 300-500 | 998,303 | 97.685 | 97.680 | 96.803 | 97.647 | 97.666 | 97.618 | 97.681 | 97.683 | 96.719 | 96.780 |
| P4 | 500-800 | 251,161 | 95.876 | 95.866 | 93.919 | 95.778 | 95.824 | 95.725 | 95.870 | 95.821 | 93.677 | 93.808 |
| P4 | 800-1159 | 49,405 | 93.567 | 93.300 | 89.398 | 93.369 | 93.478 | 93.357 | 93.547 | 93.323 | 88.704 | 88.847 |
| P5 | all | 3,551 | 99.803 | 99.803 | 99.803 | 99.747 | 99.803 | 99.324 | 99.803 | 99.803 | 99.324 | 99.803 |
| P5 | 157-300 | 1,329 | 100.000 | 100.000 | 100.000 | 99.850 | 100.000 | 99.248 | 100.000 | 100.000 | 99.248 | 100.000 |
| P5 | 300-500 | 1,506 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 99.535 | 100.000 | 100.000 | 99.535 | 100.000 |
| P5 | 500-800 | 403 | 99.007 | 99.007 | 99.007 | 99.007 | 99.007 | 99.007 | 99.007 | 99.007 | 99.007 | 99.007 |
| P5 | 800-1159 | 313 | 99.042 | 99.042 | 99.042 | 99.042 | 99.042 | 99.042 | 99.042 | 99.042 | 99.042 | 99.042 |
| P6 | all | 906 | 99.448 | 99.448 | 99.448 | 99.448 | 99.448 | 99.448 | 99.448 | 99.448 | 99.448 | 99.448 |
| P6 | 157-300 | 70 | 98.571 | 98.571 | 98.571 | 98.571 | 98.571 | 98.571 | 98.571 | 98.571 | 98.571 | 98.571 |
| P6 | 300-500 | 612 | 99.837 | 99.837 | 99.837 | 99.837 | 99.837 | 99.837 | 99.837 | 99.837 | 99.837 | 99.837 |
| P6 | 500-800 | 220 | 98.636 | 98.636 | 98.636 | 98.636 | 98.636 | 98.636 | 98.636 | 98.636 | 98.636 | 98.636 |
| P6 | 800-1159 | 4 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P7 | all | 1,999,996 | 99.606 | 99.594 | 99.488 | 99.587 | 99.601 | 99.506 | 99.603 | 99.604 | 99.369 | 99.465 |
| P7 | 157-300 | 559,659 | 99.732 | 99.732 | 99.571 | 99.691 | 99.722 | 99.519 | 99.723 | 99.732 | 99.348 | 99.555 |
| P7 | 300-500 | 1,078,000 | 99.596 | 99.595 | 99.509 | 99.585 | 99.592 | 99.544 | 99.595 | 99.596 | 99.451 | 99.502 |
| P7 | 500-800 | 311,403 | 99.404 | 99.404 | 99.272 | 99.392 | 99.399 | 99.332 | 99.403 | 99.400 | 99.195 | 99.263 |
| P7 | 800-1159 | 50,934 | 99.676 | 99.223 | 99.456 | 99.672 | 99.676 | 99.613 | 99.674 | 99.613 | 98.918 | 98.942 |

#### Q6 table B (q9999): proposed formula bounds derived from COCONUT (COCONUT (P2) molecules passing F1 and S1 with C >= 1; per mass bin q99.99 upper, q0.01 lower; n = 440,124 of 450,736)

| mass bin | max C/H/N/O/P/S | max F/Cl/Br/I | min C | H/C range | max N/C | max O/C | max P/C | max S/C | max X/C | RDBE range |
|---|---|---|---|---|---|---|---|---|---|---|
| 157-300 | 22/44/8/10/2/6 | 6/5/3/1 | 1 | 0.0-4.0 | 1.34 | 3.34 | 1.0 | 2.0 | 2.0 | 0-16 |
| 300-500 | 35/70/9/15/3/5 | 6/7/4/2 | 3 | 0.26-2.5 | 0.73 | 2.17 | 0.34 | 0.45 | 1.0 | 0-24 |
| 500-800 | 56/106/13/24/4/6 | 6/6/6/3 | 6 | 0.2-2.36 | 0.6 | 2.0 | 0.4 | 0.27 | 1.14 | 0-34 |
| 800-1159 | 79/152/19/36/6/7 | 6/6/7/4 | 15 | 0.38-2.09 | 0.5 | 1.5 | 0.3 | 0.24 | 0.39 | 0-44 |

Structure caps (per molecule, all bins): {"n_r3": 3, "n_r4": 2, "pat_OO": 2, "pat_NN_nonarom": 3, "pat_NO_neutral_single": 3, "pat_SS": 4, "pat_aminal": 5, "pat_hemiaminal": 2, "pat_orthoester": 1}; forbidden groups (COCONUT prevalence below the level): carbodiimide, cyclopropene, diazo, isocyanate, ketene, phosphonium, sulfonyl_halide, thiirane; soft: {"np_min": -2.26, "sa_max": 8.76}

#### Q6 table B (q999): proposed formula bounds derived from COCONUT (COCONUT (P2) molecules passing F1 and S1 with C >= 1; per mass bin q99.9 upper, q0.1 lower; n = 440,124 of 450,736)

| mass bin | max C/H/N/O/P/S | max F/Cl/Br/I | min C | H/C range | max N/C | max O/C | max P/C | max S/C | max X/C | RDBE range |
|---|---|---|---|---|---|---|---|---|---|---|
| 157-300 | 21/40/6/9/1/4 | 3/3/2/1 | 3 | 0.41-2.67 | 0.86 | 1.67 | 0.25 | 0.6 | 0.86 | 0-15 |
| 300-500 | 33/62/8/14/2/3 | 2/4/3/1 | 8 | 0.46-2.13 | 0.5 | 1.0 | 0.12 | 0.22 | 0.5 | 0-21 |
| 500-800 | 53/96/10/22/2/4 | 0/4/5/1 | 12 | 0.47-2.07 | 0.5 | 1.07 | 0.14 | 0.16 | 0.38 | 0-28 |
| 800-1159 | 76/140/16/33/3/4 | 0/2/5/0 | 22 | 0.58-2.0 | 0.4 | 0.92 | 0.12 | 0.12 | 0.2 | 0-38 |

Structure caps (per molecule, all bins): {"n_r3": 2, "n_r4": 1, "pat_OO": 1, "pat_NN_nonarom": 2, "pat_NO_neutral_single": 2, "pat_SS": 1, "pat_aminal": 2, "pat_hemiaminal": 1, "pat_orthoester": 1}; forbidden groups (COCONUT prevalence below the level): CF3, P_N, acyl_halide, allene, azide, aziridine, carbodiimide, cyclopropene, diazo, dithioacetal, halogen_on_NOS, isocyanate, isonitrile, isothiocyanate, ketene, nitroso, phosphine, phosphonium, sulfonyl_halide, thiirane; soft: {"np_min": -1.76, "sa_max": 7.84}

#### Recommended bound table: each bound at the generous (COCONUT q99.99) and tight (q99.9) level, with the share of each population it removes on its own

| bound | generous value (bins 157-300/300-500/500-800/800-1159) | removed % gen: P2 / P3 / P1 / P5 / P6 | removed % gen: P7 | tight value | removed % tight: P2 / P3 / P1 / P5 / P6 | removed % tight: P7 |
|---|---|---|---|---|---|---|
| F1_elements_CHNOPS_FClBrI | elements C,H,N,O,P,S,F,Cl,Br,I only | 0.535 / 0.946 / 0.000 / 0.113 / 0.110 | 0.141 | elements C,H,N,O,P,S,F,Cl,Br,I only | 0.535 / 0.946 / 0.000 / 0.113 / 0.110 | 0.141 |
| F2_even_electron_formula | even-electron formula (H+X+N+P even) | 1.691 / 1.371 / 0.000 / 0.000 / 0.000 | 0.134 | even-electron formula (H+X+N+P even) | 1.691 / 1.371 / 0.000 / 0.000 / 0.000 | 0.134 |
| F3_rdbe_ge_0 | RDBE (charge-adjusted) >= 0 | 0.397 / 0.026 / 0.000 / 0.000 / 0.000 | 0.016 | RDBE (charge-adjusted) >= 0 | 0.397 / 0.026 / 0.000 / 0.000 / 0.000 | 0.016 |
| F4_count_Br | Br <= 3/4/6/7 | 0.002 / 0.012 / 0.000 / 0.000 / 0.000 | 0.002 | Br <= 2/3/5/5 | 0.033 / 0.052 / 0.000 / 0.000 / 0.000 | 0.019 |
| F4_count_C | C <= 22/35/56/79 | 0.012 / 0.010 / 0.000 / 0.000 / 0.000 | 0.005 | C <= 21/33/53/76 | 0.091 / 0.067 / 0.000 / 0.000 / 0.000 | 0.071 |
| F4_count_Cl | Cl <= 5/7/6/6 | 0.006 / 0.020 / 0.000 / 0.000 / 0.000 | 0.004 | Cl <= 3/4/4/2 | 0.062 / 0.147 / 0.000 / 0.000 / 0.000 | 0.054 |
| F4_count_F | F <= 6/6/6/6 | 0.006 / 0.473 / 0.000 / 0.000 / 0.000 | 0.143 | F <= 3/2/0/0 | 0.071 / 2.669 / 0.000 / 0.084 / 0.883 | 1.426 |
| F4_count_H | H <= 44/70/106/152 | 0.004 / 0.005 / 0.000 / 0.000 / 0.000 | 0.001 | H <= 40/62/96/140 | 0.077 / 0.080 / 0.000 / 0.028 / 0.000 | 0.029 |
| F4_count_I | I <= 1/2/3/4 | 0.002 / 0.007 / 0.000 / 0.000 / 0.000 | 0.000 | I <= 1/1/1/0 | 0.037 / 0.103 / 0.532 / 0.000 / 0.110 | 0.012 |
| F4_count_N | N <= 8/9/13/19 | 0.009 / 0.016 / 0.000 / 0.000 / 0.000 | 0.005 | N <= 6/8/10/16 | 0.057 / 0.101 / 0.000 / 0.000 / 0.000 | 0.057 |
| F4_count_O | O <= 10/15/24/36 | 0.007 / 0.006 / 0.000 / 0.000 / 0.000 | 0.005 | O <= 9/14/22/33 | 0.043 / 0.038 / 0.000 / 0.000 / 0.000 | 0.033 |
| F4_count_P | P <= 2/3/4/6 | 0.006 / 0.007 / 0.000 / 0.000 / 0.000 | 0.002 | P <= 1/2/2/3 | 0.053 / 0.064 / 0.000 / 0.028 / 0.000 | 0.028 |
| F4_count_S | S <= 6/5/6/7 | 0.004 / 0.005 / 0.000 / 0.000 / 0.000 | 0.003 | S <= 4/3/4/4 | 0.045 / 0.066 / 0.000 / 0.000 / 0.000 | 0.030 |
| F5_HC_range | H/C in 0.0-4.0/0.26-2.5/0.2-2.36/0.38-2.09 | 0.045 / 0.184 / 0.000 / 0.056 / 0.000 | 0.022 | H/C in 0.41-2.67/0.46-2.13/0.47-2.07/0.58-2.0 | 0.238 / 1.021 / 0.000 / 2.168 / 0.221 | 0.224 |
| F6_ratio_N_C | N/C <= 1.34/0.73/0.6/0.5 | 0.028 / 0.032 / 0.532 / 0.000 / 0.000 | 0.009 | N/C <= 0.86/0.5/0.5/0.4 | 0.106 / 0.195 / 0.532 / 0.000 / 0.331 | 0.088 |
| F6_ratio_O_C | O/C <= 3.34/2.17/2.0/1.5 | 0.029 / 0.020 / 0.000 / 0.000 / 0.000 | 0.006 | O/C <= 1.67/1.0/1.07/0.92 | 0.112 / 0.115 / 0.000 / 0.535 / 0.000 | 0.063 |
| F6_ratio_P_C | P/C <= 1.0/0.34/0.4/0.3 | 0.028 / 0.019 / 0.000 / 0.000 / 0.000 | 0.006 | P/C <= 0.25/0.12/0.14/0.12 | 0.114 / 0.139 / 0.000 / 0.479 / 0.000 | 0.064 |
| F6_ratio_S_C | S/C <= 2.0/0.45/0.27/0.24 | 0.028 / 0.024 / 0.000 / 0.000 / 0.000 | 0.007 | S/C <= 0.6/0.22/0.16/0.12 | 0.123 / 0.218 / 0.532 / 0.084 / 0.000 | 0.082 |
| F6_ratio_hal_C | X/C <= 2.0/1.0/1.14/0.39 | 0.028 / 0.288 / 0.000 / 0.000 / 0.000 | 0.042 | X/C <= 0.86/0.5/0.38/0.2 | 0.097 / 0.728 / 0.000 / 0.028 / 0.000 | 0.269 |
| F7_rdbe_max | RDBE <= 16/24/34/44 | 0.398 / 0.039 / 0.000 / 0.000 / 0.000 | 0.010 | RDBE <= 15/21/28/38 | 0.464 / 0.113 / 0.000 / 0.028 / 0.000 | 0.026 |
| F8_C_min | C >= 1/3/6/15 | 0.023 / 0.016 / 0.000 / 0.000 / 0.000 | 0.002 | C >= 3/8/12/22 | 0.113 / 0.333 / 0.000 / 0.084 / 0.000 | 0.109 |
| S1_neutral_single_closed_shell | net charge 0, one component, no radical, no isotope label | 2.192 / 1.615 / 0.000 / 0.000 / 0.000 | 0.126 | net charge 0, one component, no radical, no isotope label | 2.192 / 1.615 / 0.000 / 0.000 / 0.000 | 0.126 |
| S2_r3_count | 3-membered rings <= 3 | 0.003 / 0.005 / 0.000 / 0.000 / 0.000 | 0.001 | 3-membered rings <= 2 | 0.020 / 0.021 / 0.000 / 0.000 / 0.000 | 0.016 |
| S3_r4_count | 4-membered rings <= 2 | 0.007 / 0.036 / 0.000 / 0.000 / 0.000 | 0.042 | 4-membered rings <= 1 | 0.042 / 0.153 / 0.000 / 0.028 / 0.000 | 0.476 |
| S4_NN_nonarom_count | NN_nonarom matches <= 3 | 0.006 / 0.024 / 0.000 / 0.000 / 0.000 | 0.002 | NN_nonarom matches <= 2 | 0.019 / 0.067 / 0.000 / 0.000 / 0.000 | 0.014 |
| S4_NO_neutral_single_count | NO_neutral_single matches <= 3 | 0.002 / 0.002 / 0.000 / 0.000 / 0.000 | 0.002 | NO_neutral_single matches <= 2 | 0.045 / 0.024 / 0.000 / 0.000 / 0.000 | 0.016 |
| S4_OO_count | OO matches <= 2 | 0.003 / 0.004 / 0.000 / 0.000 / 0.000 | 0.000 | OO matches <= 1 | 0.021 / 0.023 / 0.000 / 0.000 / 0.000 | 0.009 |
| S4_SS_count | SS matches <= 4 | 0.003 / 0.002 / 0.000 / 0.000 / 0.000 | 0.001 | SS matches <= 1 | 0.086 / 0.045 / 0.000 / 0.000 / 0.000 | 0.066 |
| S4_aminal_count | aminal matches <= 5 | 0.002 / 0.002 / 0.000 / 0.000 / 0.000 | 0.001 | aminal matches <= 2 | 0.059 / 0.035 / 0.000 / 0.000 / 0.000 | 0.058 |
| S4_hemiaminal_count | hemiaminal matches <= 2 | 0.001 / 0.003 / 0.000 / 0.000 / 0.000 | 0.004 | hemiaminal matches <= 1 | 0.036 / 0.029 / 0.000 / 0.000 / 0.000 | 0.053 |
| S4_orthoester_count | orthoester matches <= 1 | 0.006 / 0.004 / 0.000 / 0.000 / 0.000 | 0.008 | orthoester matches <= 1 | 0.006 / 0.004 / 0.000 / 0.000 / 0.000 | 0.008 |
| S5_no_forbidden_groups | none of 8 groups | 0.034 / 0.526 / 0.000 / 0.000 / 0.331 | 0.151 | none of 20 groups | 0.550 / 4.299 / 0.000 / 0.056 / 1.214 | 2.223 |
| soft_np_min | NP-likeness >= -2.26 | 0.095 / 2.600 / 0.532 / 0.000 / 0.110 | 0.116 | NP-likeness >= -1.76 | 0.967 / 9.870 / 1.064 / 0.000 / 0.442 | 0.977 |
| soft_sa_max | SA <= 8.76 | 0.100 / 0.041 / 0.000 / 0.000 / 0.000 | 0.007 | SA <= 7.84 | 1.009 / 0.415 / 0.000 / 0.056 / 0.000 | 0.338 |


### Inferences
- **Recommended for a generator.** Use the generous table as the hard bound set:
  - elements CHNOPS plus F, Cl, Br, I;
  - net charge 0, one component, closed shell, unlabelled, zwitterions allowed;
  - integer RDBE from 0 to 16 / 24 / 34 / 44 by bin;
  - the per-bin count, H/C and ratio caps of table B (q9999);
  - at most 3 three-membered and 2 four-membered rings, at most 2 O-O, 3 non-aromatic N-N and 3 neutral N-O bonds;
  - the eight-group ban.

  Out of sample it costs 0.17 % of P5, 0.44 % of P6 and one drug in P1. The tight table costs 2-3 % of the dev panels, mostly through H/C and the P/C, O/C and fluorine caps, and should not be hard-coded.
- **Do not adopt the Seven Golden Rules unchanged** for this test. Their element set excludes iodine, which appears in P1 (thyroid hormone metabolites), P5 and P6. Their P/C <= 0.3 rejects small phosphorylated metabolites that make up 0.5 % of the absent cohort. Their count limits (for example Br <= 5 below 500 Da) are looser than COCONUT's tails, so they add little.
- **One known cost of the generous N/C cap**: the drug famotidine (N/C 0.875). If drug-like synthetic test molecules matter, the cap could take tier A's 99.9 % quantile (0.83 overall) instead. That would be a decision, not a measurement.

### Gaps
- Rule 3 (isotope patterns) and rule 7 (TMS) cannot be evaluated on structures.
- The tight thresholds and the forbidden-group candidate list were chosen once, before evaluation, and were not tuned. They should not be tuned on P5 and P6 now that those panels have been used here as checks.

## 7. Formula-space size within +/-5 ppm under permissive, Seven-Golden-Rule and proposed bounds

### Takeaway
At a realistic natural-product mass defect the number of candidate formulas grows from tens below 350 Da to millions at 1,100 Da under permissive valence limits (8 at 200.105, 158 at 348.184, 16,654 at 700.31, 3.84 M at 1,099.69). The Seven Golden Rules cut that 3-15 fold and the generous bounds 4-63 fold. The pool holds only 1-61 distinct ten-element formulas in the same windows. Unconstrained formula generation explodes with mass, and the existing formula set is already a much stronger restriction than any chemistry rule.

### Cited Findings
- **The enumerator** ([formula_space.py](scripts/bounds/formula_space.py), numba; output [q7_formula_space.csv](out/q7_formula_space.csv)):
  - It loops over I, Br, Cl, S, P, F, O, N and C, each bounded by the remaining mass, and solves H from the mass, since at most one H count fits 5 ppm. It keeps C >= 1 and |m - M| <= 5e-6 M, using RDKit's monoisotopic masses.
  - (i) **Permissive** is the paper's LEWIS parity plus SENIOR with maximum valences N5, P5, S6. A stricter ground-valence variant requires RDBE >= 0.
  - (ii) **Seven Golden Rules** are rules 1, 2, 4, 5 and 6, with I = 0 as the rules require.
  - (iii) **Proposed** applies the formula part of the generous and tight tables.
  - Each nominal mass is evaluated at the exact value (200.0000 and so on) and at the median RDKit mass of COCONUT molecules within +/-0.5 Da (200.1049, 300.1263, 348.1838, 500.2563, 700.3100, 900.4507, 1,099.6942), where real molecules sit.
- **Counts at the COCONUT-median centres:**
  - permissive: 8 / 101 / 158 / 1,409 / 16,654 / 264,938 / 3,842,492;
  - Seven Golden Rules, common: 2 / 35 / 46 / 382 / 3,997 / 17,535 / 294,869;
  - generous: 1 / 24 / 26 / 167 / 1,597 / 4,214 / 138,710;
  - tight: 1 / 8 / 13 / 35 / 263 / 564 / 1,162;
  - generous CHNOPS-only: 1 / 6 / 7 / 28 / 123 / 274 / 332.

  At the exact integer centres the counts are higher below 900 Da (for example 678 permissive at 348.0000), because halogen- and sulfur-rich formulas have negative mass defects. Source: [q7_formula_space.csv](out/q7_formula_space.csv).
- **Observed distinct formulas in the same windows**, counting neutral, unlabelled, single-component rows only, because RDKit's mass of charged rows is electron-corrected and of labelled rows is isotope-shifted:
  - COCONUT: 1 / 2 / 2 / 1 / 4 / 2 / 1;
  - tier A: 1 / 4 / 4 / 2 / 4 / 2 / 1;
  - whole pool: 5 / 18 / 18 / 53 / 88 / 40 / 15 (1 / 13 / 13 / 33 / 61 / 33 / 11 within the ten elements).
  - Pool rows behind them: 4,375 at 200.105 Da (almost all C10H16O4), 9,249 at 348.184, 51 at 1,099.69.

  Source: [q7_formula_space.csv](out/q7_formula_space.csv).
- **Every observed ten-element formula lies inside the permissive set**, and 59 of 61 at 700.31 Da pass the generous bounds. Kind and Fiehn's exhaustive CHNOPS count below 2,000 Da fell from 8.0 billion to 623 million formulas, a 13-fold cut, with their rules 4-6. Source: [Kind and Fiehn 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/) Table 4.

#### Q7 table: candidate formulas within +/-5 ppm (enumerated) and distinct formulas observed (neutral, unlabelled, single-component rows)

| M | centre | centre (Da) | +/- mDa | (i) permissive (SENIOR max valence) | (i) ground valence, RDBE >= 0 | (i) ground, CHNOPS only | (ii) KF common | (ii) KF extended | (iii) generous | (iii) generous, CHNOPS only | (iii) tight | COCONUT formulas | tier A formulas | pool formulas | pool formulas in 10 elements | pool formulas passing generous | pool formulas passing tight | pool rows | tier A rows | COCONUT rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200.0 | exact | 200.0 | 1.0 | 22 | 16 | 5 | 9 | 18 | 15 | 5 | 8 | 0 | 2 | 12 | 9 | 8 | 4 | 202 | 5 | 0 |
| 200.0 | coconut_median | 200.1049 | 1.001 | 8 | 2 | 1 | 2 | 4 | 1 | 1 | 1 | 1 | 1 | 5 | 1 | 1 | 1 | 4375 | 152 | 70 |
| 300.0 | exact | 300.0 | 1.5 | 273 | 162 | 24 | 102 | 187 | 84 | 9 | 36 | 2 | 6 | 35 | 29 | 24 | 11 | 2442 | 12 | 3 |
| 300.0 | coconut_median | 300.1263 | 1.501 | 101 | 33 | 10 | 35 | 65 | 24 | 6 | 8 | 2 | 4 | 18 | 13 | 12 | 5 | 7904 | 99 | 11 |
| 348.0 | exact | 348.0 | 1.74 | 678 | 378 | 42 | 226 | 454 | 182 | 18 | 56 | 1 | 5 | 62 | 51 | 44 | 29 | 1082 | 14 | 2 |
| 348.0 | coconut_median | 348.1838 | 1.741 | 158 | 39 | 10 | 46 | 97 | 26 | 7 | 13 | 2 | 4 | 18 | 13 | 13 | 5 | 9249 | 171 | 44 |
| 500.0 | exact | 500.0 | 2.5 | 7348 | 3630 | 235 | 2211 | 4082 | 1402 | 69 | 294 | 0 | 0 | 66 | 64 | 55 | 23 | 295 | 0 | 0 |
| 500.0 | coconut_median | 500.2563 | 2.501 | 1409 | 273 | 53 | 382 | 758 | 167 | 28 | 35 | 1 | 2 | 53 | 33 | 32 | 12 | 1364 | 6 | 5 |
| 700.0 | exact | 700.0 | 3.5 | 77660 | 34493 | 1096 | 18504 | 32282 | 10929 | 219 | 1031 | 0 | 0 | 27 | 27 | 22 | 10 | 40 | 0 | 0 |
| 700.0 | coconut_median | 700.31 | 3.502 | 16654 | 3057 | 302 | 3997 | 7303 | 1597 | 123 | 263 | 4 | 4 | 88 | 61 | 59 | 29 | 585 | 15 | 15 |
| 900.0 | exact | 900.0 | 4.5 | 494102 | 203169 | 3566 | 91031 | 143719 | 49154 | 630 | 1428 | 0 | 0 | 7 | 5 | 5 | 2 | 8 | 0 | 0 |
| 900.0 | coconut_median | 900.4507 | 4.502 | 264938 | 140274 | 1230 | 17535 | 45837 | 4214 | 274 | 564 | 2 | 2 | 40 | 33 | 33 | 21 | 160 | 8 | 8 |
| 1100.0 | exact | 1100.0 | 5.5 | 2287284 | 884449 | 9282 | 324032 | 501077 | 175866 | 1068 | 3426 | 0 | 0 | 4 | 3 | 3 | 2 | 6 | 0 | 0 |
| 1100.0 | coconut_median | 1099.6942 | 5.498 | 3842492 | 2043605 | 9490 | 294869 | 572793 | 138710 | 332 | 1162 | 1 | 1 | 15 | 11 | 9 | 8 | 51 | 1 | 1 |


### Inferences
- Above 700 Da, neither the Seven Golden Rules nor the generous bounds bring formula space anywhere near the pool's 10-100 formulas per window: 1,597-138,710 candidate formulas remain. Most surviving candidates are halogen- or sulfur-heavy combinations that natural products almost never use (the generous CHNOPS-only count is 123-332).
- A formula generator that is not anchored to known formulas, or to strongly learned element priors, would flood high-mass windows with formulas no spectrum supports.

### Gaps
- Formula counts are per window centre and do not average over the mass-defect distribution. The two centres per mass bracket the realistic and the halogen-rich cases.
- The enumerator ignores B, Si, Se, As and metals, whose observed formulas are listed separately in the table.

## 8. Formula novelty: do novel molecules need new formulas, and do NP67's new structures bring them?

### Takeaway
Rarely, in both directions. Of the dev molecules absent from PubChem and COCONUT, 98.4 % carry a formula some other pool molecule already has; 96.4 % of the post-2024 temporal molecules do. COCONUT alone covers 71.0 % and 66.1 %, tier A 84.9 % and 78.9 %. Coverage falls with mass, to 94.8 % and 89.1 % in the 500-800 Da bin. Of the 2 M sampled NP67 structures, 97.6 % are new to the pool by key, yet only 1.96 % of those carry a formula the pool lacks: 0.25 % below 300 Da, 26.3 % above 800 Da. The panel molecules with unseen formulas are 67 % phosphorus-containing and only 5 % CHNO-only.

### Cited Findings
- **Method.**
  - All 93,003,451 pool rows were parsed once with RDKit, giving 3,720,166 distinct formulas over 92,974,680 rows; 497 final-slice rows were excluded and 28,274 rows were unparseable ([pool_pass.py](scripts/bounds/pool_pass.py), log `bounds/logs/pool_pass.log`). This is equivalent to the 5 ppm window restriction, because an identical formula implies an identical mass.
  - For each P5 and P6 dev molecule, the formula counts as present when another molecule in the reference set carries it. The pool rows of all 4,457 P5 and P6 dev molecules (matched by molecule_key) are removed first, so no panel molecule is its own precedent or another panel molecule's.
  - COCONUT means pool rows flagged in_coconut, cross-checked against the CSV: 71.0 against 71.1 %.
  - Output: [novelty.py](scripts/bounds/novelty.py), written to [q8_forward.csv](out/q8_forward.csv).
- **Forward.**
  - P5 (n = 3,551): formula present in COCONUT 70.99 %, tier A 84.91 %, pool 98.37 %. By bin the pool share is 99.85 / 98.47 / 94.79 / 96.17 % and the COCONUT share 81.6 / 71.7 / 54.3 / 44.1 %. The median number of other pool rows with the same formula is 439.
  - P6 (n = 906): COCONUT 66.11 %, tier A 78.92 %, pool 96.36 %; pool by bin 100.0 / 98.53 / 89.09 / 100.0 % (n = 4 above 800 Da). Median 211.5 rows with the same formula.
  - Source: [q8_forward.csv](out/q8_forward.csv).
- **The 91 dev molecules with a formula found nowhere else in the pool** (58 from P5, 33 from P6; 83 distinct formulas; median mass 568 Da):
  - 67.0 % contain P, 29.7 % S, 14.3 % a halogen and 4.4 % As; 5.5 % are CHNO-only.
  - 90.1 % pass the Seven Golden Rules, 93.4 % the generous formula bounds and 74.7 % the tight ones. Molecules whose formula the pool already has pass at 99.5 %, 99.98 % and 97.9 %.
  - Source: [novelty_misses.py](scripts/bounds/novelty_misses.py), written to [q8_forward_misses.csv](out/q8_forward_misses.csv).
- **Reverse, NP67 sample (n = 1,999,996).**
  - 2.40 % are pool molecules by metric key or InChIKey block, matched against a sorted array of 64-bit codes of all 93 M pool keys. 1,951,943 are new.
  - 1.96 % of the new ones carry a formula absent from the pool; 12.1 % one absent from tier A and 17.8 % one absent from COCONUT.
  - By bin, absent from the pool: 0.25 / 0.75 / 5.01 / 26.34 %. That is 33,935 distinct novel formulas among 239,022 distinct formulas of new structures.
  - Source: [q8_reverse.csv](out/q8_reverse.csv).
- **Plausibility of NP67's novel-formula structures** (n = 38,175), compared with new structures whose formula the pool has:
  - Heavier (median 676 Da against 368) and more heteroatom-rich (median 14 heteroatoms against 6).
  - More often S (29.4 % against 8.0 %), P (12.3 % against 0.7 %) and halogen (47.9 % against 11.5 %), and more often charged or radical (4.9 % against 1.5 %).
  - Equally NP-like (median NP 1.10 against 1.06), but harder to synthesise (SA 5.35 against 4.01).
  - 89.7 % pass the Seven Golden Rules, 90.1 % the generous bounds and 71.8 % the tight bounds; the known-formula ones pass at 99.6, 99.5 and 96.4 %.
  - The most frequent novel formulas are large CHO glycoside formulas such as C42H68O20 and C37H52O18, and polyhalogenated small ones such as C14H22BrClO2.
  - Source: [q8_reverse_plausibility.csv](out/q8_reverse_plausibility.csv); `bounds/logs/novelty.log`.

#### Q8 table A: formula novelty of the dev panels (other molecules only; every P5/P6 dev molecule's own rows removed)

| pop | bin | n | % formula in COCONUT (pool in_coconut rows) | % formula in COCONUT CSV | % formula in tier A | % formula anywhere in pool | median pool rows with the formula |
|---|---|---|---|---|---|---|---|
| P5 | all | 3551 | 71.0 | 71.1 | 84.9 | 98.4 | 439.0 |
| P5 | 157-300 | 1329 | 81.6 | 81.8 | 94.1 | 99.8 | 3748.0 |
| P5 | 300-500 | 1506 | 71.7 | 71.8 | 83.8 | 98.5 | 381.0 |
| P5 | 500-800 | 403 | 54.3 | 54.3 | 68.7 | 94.8 | 43.0 |
| P5 | 800-1159 | 313 | 44.1 | 44.1 | 72.2 | 96.2 | 18.0 |
| P6 | all | 906 | 66.1 | 66.2 | 78.9 | 96.4 | 211.5 |
| P6 | 157-300 | 70 | 82.9 | 84.3 | 94.3 | 100.0 | 2674.0 |
| P6 | 300-500 | 612 | 72.9 | 72.9 | 86.3 | 98.5 | 285.5 |
| P6 | 500-800 | 220 | 42.7 | 42.7 | 54.1 | 89.1 | 16.0 |
| P6 | 800-1159 | 4 | 25.0 | 25.0 | 50.0 | 100.0 | 3.0 |

#### Q8 table E: dev-panel molecules by whether another pool molecule carries their formula (element profile %, rule passes %)

| panel | group | n | distinct_formulas | median_mass | pct_has_P | pct_has_S | pct_has_halogen | pct_has_As | pct_CHNO_only | pct_pass_kf_common | pct_pass_generous_formula | pct_pass_tight_formula |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P5 | formula elsewhere in pool | 3493 | 2503 | 330.1 | 11.6 | 13.2 | 1.1 | 0.0 | 74.4 | 99.6 | 100.0 | 97.9 |
| P5 | formula not in pool | 58 | 57 | 522.1 | 67.2 | 34.5 | 5.2 | 6.9 | 8.6 | 84.5 | 89.7 | 60.3 |
| P6 | formula elsewhere in pool | 873 | 749 | 439.4 | 9.0 | 7.7 | 8.1 | 0.0 | 76.4 | 99.4 | 99.9 | 98.3 |
| P6 | formula not in pool | 33 | 28 | 570.2 | 66.7 | 21.2 | 30.3 | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| both | formula elsewhere in pool | 4366 | 3105 | 356.1 | 11.1 | 12.1 | 2.5 | 0.0 | 74.8 | 99.5 | 100.0 | 97.9 |
| both | formula not in pool | 91 | 83 | 568.1 | 67.0 | 29.7 | 14.3 | 4.4 | 5.5 | 90.1 | 93.4 | 74.7 |

#### Q8 table B: NP67 sample, structures new to the pool and their formulas

| bin | n | pct_in_pool_by_key | n_new | pct_new_formula_not_in_pool | pct_new_formula_not_in_tierA | pct_new_formula_not_in_coconut | distinct_new_formulas | distinct_new_formulas_not_in_pool |
|---|---|---|---|---|---|---|---|---|
| all | 1999996 | 2.40 | 1951943 | 1.96 | 12.10 | 17.80 | 239022 | 33935 |
| 157-300 | 559659 | 6.39 | 523910 | 0.25 | 3.53 | 9.99 | 28993 | 1221 |
| 300-500 | 1078000 | 0.99 | 1067296 | 0.75 | 8.77 | 14.87 | 99280 | 7288 |
| 500-800 | 311403 | 0.36 | 310273 | 5.01 | 29.89 | 33.48 | 81497 | 14148 |
| 800-1159 | 50934 | 0.92 | 50464 | 26.34 | 61.97 | 64.63 | 29252 | 11278 |

#### Q8 table C: plausibility of NP67 structures by formula novelty (%, medians)

| group | n | pct_of_sample | median_mass | pct_pass_kf_common | pct_pass_generous | pct_pass_generous_formula | pct_pass_tight | pct_has_N | pct_has_S | pct_has_P | pct_has_halogen | median_heteroatoms | median_np | median_sa | median_rdbe | pct_charged_or_radical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| new, formula in pool | 1913768.00 | 95.69 | 368.14 | 99.58 | 99.51 | 99.72 | 96.37 | 50.92 | 8.02 | 0.66 | 11.46 | 6.00 | 1.06 | 4.01 | 9.00 | 1.52 |
| new, formula not in pool | 38175.00 | 1.91 | 676.05 | 89.74 | 90.05 | 90.54 | 71.77 | 56.74 | 29.35 | 12.27 | 47.91 | 14.00 | 1.10 | 5.35 | 10.00 | 4.86 |
| in pool (by key) | 48053.00 | 2.40 | 238.12 | 98.54 | 99.47 | 99.54 | 95.54 | 62.95 | 11.05 | 1.59 | 20.54 | 4.00 | -0.35 | 2.38 | 6.00 | 0.28 |

#### Q8 table D: seeded random examples of new NP67 structures whose formula is not in the pool

| mass | formula | smiles |
|---|---|---|
| 738.3170755120001 | C41H51ClO10 | CC1C2C(C34COCC(C3)OC4=O)OC(=O)C3(O)C(C)(CCCC34C=CCC4C3CCC4CCCC3(CCl)O4)C2CC12CC(c1ccoc1)OC2=O |
| 715.195101808 | C36H39Cl2NO10 | CCCCc1c(Cl)c(O)c(Cl)c2c1C(=O)C1(CC(O)=C(CCC3=CCN=C3)COCC(O)CO)C=c3oc(=O)cc(C(C)C)c(=O)c3=C1O2 |
| 250.943648198 | C5H9Cl3NO2P | CC=N[PH](Cl)(Cl)CC(Cl)C(=O)O |
| 1026.4181008240002 | C40H67BrN16O9S | CC(C)C(NC(=O)C(CCCNC(=N)N)NC(=O)C(CCCNC(=N)N)NC(=O)C(CCCNC(=N)N)NC(=O)NCCc1ccc(O)c(Br)c1)C(=O)NC(CS)C(=O)N1CCCC1C(=O)O |
| 462.02115598 | C16H25BrCl2O6 | CC(=O)OC(CCC1OC(O)(C(Br)OC(C)=O)CC1C)CC(Cl)CCl |
| 940.195520232 | C49H41BrN4O11 | O=C1N=C2Cc3ccc(cc3)Oc3cc(ccc3O)C3C(O)C(O)c4cccc(c4/C=C\c4ccccc4C(=O)NC(CO)C(=O)NC1=C2O)CCN3C(=O)C=Cc1ccc(O)c(Br)c1 |
| 604.1963123119998 | C21H36N2O18 | NC(=O)C(=O)NC1C(OC2C(OC3C(CO)OC(O)C(O)C3O)OC(CO)C(O)C2O)OC(C(O)CO)C(O)C1O |
| 1110.727232716 | C70H98N2O9 | CNCc1cc2cc(c1)C1(C)CC3(CCCC3)C34CC5CC(CCC6CCCC6)CCC5(O)C(=O)OCC(=O)/C=C(/C(c5ccc(cc5)-c5cccc(c5)CNCC2)C(O1)C(=O)O3)C4C(C)CCCCC(O)CCCCCC(C)CO |
| 742.9626295960002 | C24H38Br3Cl2NO6 | CCCC(C)C(NC)C(Br)=C(Br)C(=O)OC(C=CBr)C(Cl)C(O)C(O)C(O)C(Cl)CCC=CC(C)O |
| 626.319475524 | C29H47ClN6O7 | CCC(C)C(NC(=O)CNC(=O)CNC(=O)C1CCN(C(=O)CCCl)CC1)C(=O)N1CCCC1C(=O)NC(C=O)C(C)C |
| 639.142672312 | C33H31Cl2NO8 | COc1cc(OC)c2c(c1Cl)OC1(C2=O)C(=O)C2(CC=C(C)C)C(=O)C(NC=Cc3cccc(Cl)c3OC)=CC(=O)C2C1C |
| 634.2392191159998 | C29H43ClO13 | CC(=O)OC1C(Cl)C(OC(C)=O)C(C)(O)C(=O)C2OC3(O)C(C)C(O)C(C(C)/C=C\C1(C)C)C(O)(O2)C(C)C3OC(C)=O |
| 892.2789793160001 | C45H48O19 | COc1c2ccc3c4c(ccc13)/C=C\c1c(O)cccc1C(C1OC(C)C(O)C(O)C(OC3OC(OC(=O)C=Cc5ccc(O)cc5)C(O)C3O)C(CO)O1)C(O)C(O)C(O)C(O2)O4 |
| 1134.1760899440003 | C51H42O30 | COC(=O)C1c2cc(Oc3c(C4OC(=O)C(OC(=O)c5cc(O)c(O)c(O)c5)C(O)C(COC(=O)c5cc(O)c(O)c(O)c5)C(COC(=O)c5cc(O)c(O)c(O)c5)O4)ccc(O)c3O)c(O)c(O)c2OC1c1cc(O)c(O)c(O)c1 |
| 517.960744412 | C19H21Br2ClN2O3 | CCC(Cc1cc(Cl)c(O)c(Br)c1)NC(=O)NCCc1ccc(O)c(Br)c1 |


### Inferences
- **Generating new formulas is not where recall is lost.** A pool restricted to formulas already in the 93 M pool would contain the formula of 98.4 % of absent-cohort and 96.4 % of temporal molecules. The binding problem is the structure within a known formula, the hundreds of isomers per formula (median 439 and 211 other rows). Step 1 can draw formulas from the existing formula set, plus a small budget near known formulas for the high-mass, P- and S-rich minority.
- **If new formulas are generated, aim them** at phosphorylated and sulfated metabolites, small polar P- and S-bearing amino acids, and arsenic or iodine conjugates. NP67's novel formulas instead lean to large glycosides and halogenated compounds; their 90 % pass rate under the bounds shows they are formula-plausible but not targeted.

### Gaps
- The panels' confirmation molecules could not be removed from the reference pool without reading them, so the reference keeps their rows. That can only raise the forward shares, and only by the few confirmation molecules sharing a formula with a dev molecule; it was not measurable.
- "New to the pool" uses the metric key or InChIKey block of the generated SMILES, not the pool's tautomer aliases (`benchmark/aliases.py`).

## 9. Pruning power of the proposed bounds on NP67 and COCONUT, and the best single bound

### Takeaway
The bounds remove almost nothing generated: NP67 already lives inside the natural envelope. The generous set removes 0.67 % of NP67, less than the 2.49 % of COCONUT it removes (salts, charges, metals), and the tight set removes 4.12 % against 3.93 %. At the dev-panel masses, the median number of new NP67 structures per 5 ppm window is 1,120 for P5 and 922 for P6. The generous bounds leave that unchanged, and the tight bounds with the soft NP and SA cuts bring it to 1,054 and 857, a cut of only 6-7 %. The best single bound is the forbidden-group list at the tight level, removing 2.22 % of NP67 against 0.55 % of COCONUT. The fluorine cap removes 1.43 % against 0.07 %, and at most one four-membered ring removes 0.48 % against 0.04 %. Crowding has to be solved by ranking, not by chemistry bounds.

### Cited Findings
- **Pass rates per mass bin** (157-300 / 300-500 / 500-800 / 800-1,159 Da; [bounds_eval.py](scripts/bounds/bounds_eval.py), written to [q9_retention_q9999.csv](out/q9_retention_q9999.csv) and [q9_retention_q999.csv](out/q9_retention_q999.csv)):

  | set | NP67 | COCONUT |
  |---|---|---|
  | generous | 99.37 / 99.37 / 99.18 / 98.98 | 97.22 / 98.11 / 96.60 / 97.07 |
  | tight | 96.46 / 96.18 / 93.93 / 95.03 | 95.37 / 96.91 / 94.98 / 95.48 |

- **Single bounds, % of NP67 against % of COCONUT removed by the bound alone** ([q9_single_bounds_q9999.csv](out/q9_single_bounds_q9999.csv), [q9_single_bounds_q999.csv](out/q9_single_bounds_q999.csv)):
  - **Generous level.** F <= 6: 0.143 against 0.006. The 8-group ban: 0.151 against 0.034. At most 2 four-membered rings: 0.042 against 0.007.
  - **Tight level.**
    - The 20-group ban: 2.223 against 0.550, but also 4.30 % of tier A, 1.21 % of P6 and 0.06 % of P5.
    - The fluorine cap (F <= 3 / 2 / 0 / 0 by bin): 1.426 against 0.071, but 2.67 % of tier A and 0.88 % of P6.
    - At most one four-membered ring: 0.476 against 0.042, and 0.03 % of P5.
  - Soft NP-likeness >= -1.76 removes 0.98 % of NP67 and 0.97 % of COCONUT, so it does not discriminate.
- **Crowding**: new NP67 structures within +/-5 ppm of each dev-panel molecule's mass, as sample counts multiplied by 65,884,557 / 2,000,000 ([crowding.py](scripts/bounds/crowding.py), written to [q9_crowding.csv](out/q9_crowding.csv)).

  | set | P5 median (IQR) | P6 median (IQR) |
  |---|---|---|
  | all new | 1,120 (296-3,393) | 922 (362-2,306) |
  | after generous | 1,120 | 922 |
  | after tight | 1,087 | 857 |
  | after tight plus soft NP and SA | 1,054 | 857 |

  The earlier NP67 study's figure of a median 2,011 new structures per 5 ppm dev query window ([c3x NP67 README](/home/dean/mass-spec-c3x-np67/results/c3x/np67/README.md), line 25) is for different targets, the tier-1 dev queries, and its own definition of "new".

#### Q6/Q9 table C (q9999): retention of the proposed bounds (% passing; for P7 the complement is the pruning)

| pop | bin | n | F1 elements | S1 neutral single closed-shell | all formula bounds | all structure bounds | all hard bounds | soft NP-likeness | soft SA |
|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 100.000 | 100.000 | 99.468 | 100.000 | 99.468 | 99.468 | 100.000 |
| P1 | 157-300 | 72 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 300-500 | 82 | 100.000 | 100.000 | 98.780 | 100.000 | 98.780 | 98.780 | 100.000 |
| P1 | 500-800 | 26 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 800-1159 | 8 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P2 | all | 450,736 | 99.465 | 97.808 | 98.092 | 97.749 | 97.513 | 99.905 | 99.900 |
| P2 | 157-300 | 78,735 | 99.454 | 97.661 | 97.701 | 97.572 | 97.224 | 99.775 | 100.000 |
| P2 | 300-500 | 223,360 | 99.717 | 98.360 | 98.661 | 98.315 | 98.105 | 99.892 | 100.000 |
| P2 | 500-800 | 93,003 | 99.028 | 96.908 | 97.416 | 96.850 | 96.603 | 99.990 | 100.000 |
| P2 | 800-1159 | 55,638 | 99.195 | 97.309 | 97.493 | 97.234 | 97.065 | 100.000 | 99.189 |
| P3 | all | 1,103,140 | 99.054 | 98.385 | 97.149 | 97.818 | 96.361 | 97.400 | 99.959 |
| P3 | 157-300 | 328,801 | 97.849 | 98.356 | 96.257 | 96.874 | 94.594 | 97.658 | 100.000 |
| P3 | 300-500 | 532,174 | 99.511 | 98.654 | 97.772 | 98.475 | 97.435 | 96.130 | 100.000 |
| P3 | 500-800 | 146,563 | 99.584 | 97.394 | 96.348 | 97.220 | 95.608 | 99.736 | 100.000 |
| P3 | 800-1159 | 95,602 | 99.846 | 98.512 | 97.975 | 98.321 | 97.610 | 100.000 | 99.525 |
| P4 | all | 1,998,663 | 97.746 | 98.389 | 95.234 | 97.923 | 94.605 | 96.242 | 99.998 |
| P4 | 157-300 | 699,794 | 98.262 | 98.753 | 97.370 | 98.220 | 96.760 | 97.828 | 100.000 |
| P4 | 300-500 | 998,303 | 98.270 | 98.757 | 96.910 | 98.383 | 96.419 | 94.246 | 100.000 |
| P4 | 500-800 | 251,161 | 95.586 | 96.834 | 86.707 | 96.273 | 85.688 | 99.018 | 99.998 |
| P4 | 800-1159 | 49,405 | 90.825 | 93.701 | 74.470 | 92.819 | 72.750 | 100.000 | 99.947 |
| P5 | all | 3,551 | 99.887 | 100.000 | 99.831 | 100.000 | 99.831 | 100.000 | 100.000 |
| P5 | 157-300 | 1,329 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P5 | 300-500 | 1,506 | 100.000 | 100.000 | 99.867 | 100.000 | 99.867 | 100.000 | 100.000 |
| P5 | 500-800 | 403 | 99.752 | 100.000 | 99.752 | 100.000 | 99.752 | 100.000 | 100.000 |
| P5 | 800-1159 | 313 | 99.042 | 100.000 | 99.042 | 100.000 | 99.042 | 100.000 | 100.000 |
| P6 | all | 906 | 99.890 | 100.000 | 99.890 | 99.669 | 99.558 | 99.890 | 100.000 |
| P6 | 157-300 | 70 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P6 | 300-500 | 612 | 99.837 | 100.000 | 99.837 | 99.673 | 99.510 | 99.837 | 100.000 |
| P6 | 500-800 | 220 | 100.000 | 100.000 | 100.000 | 99.545 | 99.545 | 100.000 | 100.000 |
| P6 | 800-1159 | 4 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P7 | all | 1,999,996 | 99.859 | 99.874 | 99.536 | 99.666 | 99.330 | 99.884 | 99.993 |
| P7 | 157-300 | 559,659 | 99.817 | 99.828 | 99.572 | 99.626 | 99.370 | 99.797 | 100.000 |
| P7 | 300-500 | 1,078,000 | 99.890 | 99.906 | 99.538 | 99.735 | 99.369 | 99.892 | 100.000 |
| P7 | 500-800 | 311,403 | 99.834 | 99.859 | 99.472 | 99.566 | 99.179 | 99.997 | 99.999 |
| P7 | 800-1159 | 50,934 | 99.815 | 99.768 | 99.491 | 99.268 | 98.983 | 100.000 | 99.747 |

#### Q6/Q9 table C (q999): retention of the proposed bounds (% passing; for P7 the complement is the pruning)

| pop | bin | n | F1 elements | S1 neutral single closed-shell | all formula bounds | all structure bounds | all hard bounds | soft NP-likeness | soft SA |
|---|---|---|---|---|---|---|---|---|---|
| P1 | all | 188 | 100.000 | 100.000 | 98.936 | 100.000 | 98.936 | 98.936 | 100.000 |
| P1 | 157-300 | 72 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P1 | 300-500 | 82 | 100.000 | 100.000 | 98.780 | 100.000 | 98.780 | 97.561 | 100.000 |
| P1 | 500-800 | 26 | 100.000 | 100.000 | 96.154 | 100.000 | 96.154 | 100.000 | 100.000 |
| P1 | 800-1159 | 8 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P2 | all | 450,736 | 99.465 | 97.808 | 97.287 | 96.977 | 96.066 | 99.033 | 98.991 |
| P2 | 157-300 | 78,735 | 99.454 | 97.661 | 96.992 | 96.267 | 95.371 | 98.749 | 99.970 |
| P2 | 300-500 | 223,360 | 99.717 | 98.360 | 97.866 | 97.780 | 96.911 | 98.541 | 99.947 |
| P2 | 500-800 | 93,003 | 99.028 | 96.908 | 96.500 | 96.004 | 94.980 | 99.878 | 99.353 |
| P2 | 800-1159 | 55,638 | 99.195 | 97.309 | 96.693 | 96.378 | 95.476 | 100.000 | 93.159 |
| P3 | all | 1,103,140 | 99.054 | 98.385 | 93.552 | 93.821 | 91.206 | 90.130 | 99.585 |
| P3 | 157-300 | 328,801 | 97.849 | 98.356 | 94.166 | 91.851 | 88.640 | 90.839 | 99.992 |
| P3 | 300-500 | 532,174 | 99.511 | 98.654 | 93.173 | 94.288 | 92.335 | 85.469 | 99.977 |
| P3 | 500-800 | 146,563 | 99.584 | 97.394 | 92.186 | 94.437 | 90.697 | 99.026 | 99.589 |
| P3 | 800-1159 | 95,602 | 99.846 | 98.512 | 95.640 | 97.057 | 94.526 | 100.000 | 95.992 |
| P4 | all | 1,998,663 | 97.746 | 98.389 | 85.793 | 90.137 | 82.942 | 84.904 | 99.979 |
| P4 | 157-300 | 699,794 | 98.262 | 98.753 | 95.923 | 93.308 | 91.177 | 90.356 | 99.999 |
| P4 | 300-500 | 998,303 | 98.270 | 98.757 | 88.080 | 90.322 | 86.476 | 78.059 | 99.999 |
| P4 | 500-800 | 251,161 | 95.586 | 96.834 | 55.003 | 81.754 | 52.584 | 93.949 | 99.967 |
| P4 | 800-1159 | 49,405 | 90.825 | 93.701 | 52.612 | 84.103 | 49.214 | 99.982 | 99.360 |
| P5 | all | 3,551 | 99.887 | 100.000 | 97.240 | 99.916 | 97.184 | 100.000 | 99.944 |
| P5 | 157-300 | 1,329 | 100.000 | 100.000 | 99.097 | 99.850 | 99.022 | 100.000 | 100.000 |
| P5 | 300-500 | 1,506 | 100.000 | 100.000 | 94.821 | 99.934 | 94.754 | 100.000 | 100.000 |
| P5 | 500-800 | 403 | 99.752 | 100.000 | 98.759 | 100.000 | 98.759 | 100.000 | 99.504 |
| P5 | 800-1159 | 313 | 99.042 | 100.000 | 99.042 | 100.000 | 99.042 | 100.000 | 100.000 |
| P6 | all | 906 | 99.890 | 100.000 | 98.344 | 98.786 | 97.792 | 99.558 | 100.000 |
| P6 | 157-300 | 70 | 100.000 | 100.000 | 100.000 | 97.143 | 97.143 | 100.000 | 100.000 |
| P6 | 300-500 | 612 | 99.837 | 100.000 | 98.529 | 99.020 | 98.039 | 99.510 | 100.000 |
| P6 | 500-800 | 220 | 100.000 | 100.000 | 97.273 | 98.636 | 97.273 | 99.545 | 100.000 |
| P6 | 800-1159 | 4 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| P7 | all | 1,999,996 | 99.859 | 99.874 | 97.639 | 96.978 | 95.881 | 99.023 | 99.662 |
| P7 | 157-300 | 559,659 | 99.817 | 99.828 | 98.834 | 97.120 | 96.461 | 98.841 | 99.998 |
| P7 | 300-500 | 1,078,000 | 99.890 | 99.906 | 97.524 | 97.009 | 96.183 | 98.845 | 99.932 |
| P7 | 500-800 | 311,403 | 99.834 | 99.859 | 95.833 | 96.677 | 93.934 | 99.805 | 99.169 |
| P7 | 800-1159 | 50,934 | 99.815 | 99.768 | 97.962 | 96.603 | 95.029 | 100.000 | 93.276 |

#### Q9 table D (q9999): each single bound, % of molecules it removes

| bound | P1_removed_pct | P2_removed_pct | P3_removed_pct | P4_removed_pct | P5_removed_pct | P6_removed_pct | P7_removed_pct | P7_removed_only_by_this_pct | P2_removed_only_by_this_pct | P7_minus_P2 | P7_over_P2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F4_count_F | 0.000 | 0.006 | 0.473 | 0.364 | 0.000 | 0.000 | 0.143 | 0.110 | 0.004 | 0.137 | 24.704 |
| S5_no_forbidden_groups | 0.000 | 0.034 | 0.526 | 0.378 | 0.000 | 0.331 | 0.151 | 0.147 | 0.027 | 0.117 | 4.424 |
| S3_r4_count | 0.000 | 0.007 | 0.036 | 0.078 | 0.000 | 0.000 | 0.042 | 0.041 | 0.006 | 0.035 | 6.250 |
| soft_np_min | 0.532 | 0.095 | 2.600 | 3.758 | 0.000 | 0.110 | 0.116 | 0.115 | 0.095 | 0.021 | 1.219 |
| F6_ratio_hal_C | 0.000 | 0.028 | 0.288 | 0.078 | 0.000 | 0.000 | 0.042 | 0.006 | 0.003 | 0.014 | 1.502 |
| S4_hemiaminal_count | 0.000 | 0.001 | 0.003 | 0.010 | 0.000 | 0.000 | 0.004 | 0.004 | 0.001 | 0.003 | 3.700 |
| S4_orthoester_count | 0.000 | 0.006 | 0.004 | 0.010 | 0.000 | 0.000 | 0.008 | 0.008 | 0.006 | 0.001 | 1.215 |
| F4_count_Br | 0.000 | 0.002 | 0.012 | 0.002 | 0.000 | 0.000 | 0.002 | 0.001 | 0.001 | 0.000 | 1.027 |
| S4_NO_neutral_single_count | 0.000 | 0.002 | 0.002 | 0.006 | 0.000 | 0.000 | 0.002 | 0.002 | 0.002 | -0.000 | 0.801 |
| S4_aminal_count | 0.000 | 0.002 | 0.002 | 0.007 | 0.000 | 0.000 | 0.001 | 0.001 | 0.002 | -0.001 | 0.451 |
| F4_count_O | 0.000 | 0.007 | 0.006 | 0.002 | 0.000 | 0.000 | 0.005 | 0.005 | 0.004 | -0.001 | 0.785 |
| F4_count_S | 0.000 | 0.004 | 0.005 | 0.018 | 0.000 | 0.000 | 0.003 | 0.000 | 0.001 | -0.002 | 0.605 |
| S4_SS_count | 0.000 | 0.003 | 0.002 | 0.001 | 0.000 | 0.000 | 0.001 | 0.000 | 0.001 | -0.002 | 0.406 |
| F4_count_I | 0.000 | 0.002 | 0.007 | 0.005 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | -0.002 | 0.045 |
| S2_r3_count | 0.000 | 0.003 | 0.005 | 0.006 | 0.000 | 0.000 | 0.001 | 0.001 | 0.002 | -0.002 | 0.173 |
| F4_count_Cl | 0.000 | 0.006 | 0.020 | 0.010 | 0.000 | 0.000 | 0.004 | 0.003 | 0.004 | -0.002 | 0.601 |
| S4_OO_count | 0.000 | 0.003 | 0.004 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | -0.002 | 0.075 |
| F4_count_H | 0.000 | 0.004 | 0.005 | 0.002 | 0.000 | 0.000 | 0.001 | 0.001 | 0.003 | -0.003 | 0.141 |
| F4_count_N | 0.000 | 0.009 | 0.016 | 0.052 | 0.000 | 0.000 | 0.005 | 0.005 | 0.006 | -0.004 | 0.589 |
| S4_NN_nonarom_count | 0.000 | 0.006 | 0.024 | 0.024 | 0.000 | 0.000 | 0.002 | 0.002 | 0.005 | -0.004 | 0.303 |
| F4_count_P | 0.000 | 0.006 | 0.007 | 0.010 | 0.000 | 0.000 | 0.002 | 0.000 | 0.001 | -0.004 | 0.298 |
| F4_count_C | 0.000 | 0.012 | 0.010 | 0.204 | 0.000 | 0.000 | 0.005 | 0.005 | 0.004 | -0.007 | 0.425 |
| F6_ratio_N_C | 0.532 | 0.028 | 0.032 | 0.035 | 0.000 | 0.000 | 0.009 | 0.007 | 0.004 | -0.019 | 0.317 |
| F8_C_min | 0.000 | 0.023 | 0.016 | 0.007 | 0.000 | 0.000 | 0.002 | 0.000 | 0.001 | -0.021 | 0.104 |
| F6_ratio_S_C | 0.000 | 0.028 | 0.024 | 0.023 | 0.000 | 0.000 | 0.007 | 0.004 | 0.004 | -0.021 | 0.254 |
| F6_ratio_P_C | 0.000 | 0.028 | 0.019 | 0.009 | 0.000 | 0.000 | 0.006 | 0.001 | 0.001 | -0.022 | 0.216 |
| F5_HC_range | 0.000 | 0.045 | 0.184 | 0.094 | 0.056 | 0.000 | 0.022 | 0.007 | 0.006 | -0.023 | 0.484 |
| F6_ratio_O_C | 0.000 | 0.029 | 0.020 | 0.008 | 0.000 | 0.000 | 0.006 | 0.001 | 0.001 | -0.023 | 0.192 |
| soft_sa_max | 0.000 | 0.100 | 0.041 | 0.002 | 0.000 | 0.000 | 0.007 | 0.006 | 0.100 | -0.094 | 0.065 |
| F3_rdbe_ge_0 | 0.000 | 0.397 | 0.026 | 0.012 | 0.000 | 0.000 | 0.016 | 0.005 | 0.000 | -0.381 | 0.040 |
| F7_rdbe_max | 0.000 | 0.398 | 0.039 | 1.040 | 0.000 | 0.000 | 0.010 | 0.001 | 0.006 | -0.388 | 0.025 |
| F1_elements_CHNOPS_FClBrI | 0.000 | 0.535 | 0.946 | 2.254 | 0.113 | 0.110 | 0.141 | 0.123 | 0.116 | -0.394 | 0.263 |
| F2_even_electron_formula | 0.000 | 1.691 | 1.371 | 1.208 | 0.000 | 0.000 | 0.134 | 0.000 | 0.000 | -1.557 | 0.080 |
| S1_neutral_single_closed_shell | 0.000 | 2.192 | 1.615 | 1.611 | 0.000 | 0.000 | 0.126 | 0.000 | 0.522 | -2.065 | 0.058 |

#### Q9 table D (q999): each single bound, % of molecules it removes

| bound | P1_removed_pct | P2_removed_pct | P3_removed_pct | P4_removed_pct | P5_removed_pct | P6_removed_pct | P7_removed_pct | P7_removed_only_by_this_pct | P2_removed_only_by_this_pct | P7_minus_P2 | P7_over_P2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S5_no_forbidden_groups | 0.000 | 0.550 | 4.299 | 7.971 | 0.056 | 1.214 | 2.223 | 1.090 | 0.434 | 1.673 | 4.041 |
| F4_count_F | 0.000 | 0.071 | 2.669 | 8.151 | 0.084 | 0.883 | 1.426 | 0.369 | 0.012 | 1.355 | 19.961 |
| S3_r4_count | 0.000 | 0.042 | 0.153 | 0.277 | 0.028 | 0.000 | 0.476 | 0.464 | 0.039 | 0.434 | 11.406 |
| F6_ratio_hal_C | 0.000 | 0.097 | 0.728 | 0.394 | 0.028 | 0.000 | 0.269 | 0.012 | 0.007 | 0.172 | 2.771 |
| S4_hemiaminal_count | 0.000 | 0.036 | 0.029 | 0.047 | 0.000 | 0.000 | 0.053 | 0.047 | 0.032 | 0.017 | 1.475 |
| soft_np_min | 1.064 | 0.967 | 9.870 | 15.096 | 0.000 | 0.442 | 0.977 | 0.893 | 0.946 | 0.011 | 1.011 |
| S4_orthoester_count | 0.000 | 0.006 | 0.004 | 0.010 | 0.000 | 0.000 | 0.008 | 0.007 | 0.006 | 0.001 | 1.215 |
| F4_count_N | 0.000 | 0.057 | 0.101 | 0.329 | 0.000 | 0.000 | 0.057 | 0.037 | 0.030 | 0.000 | 1.006 |
| S4_aminal_count | 0.000 | 0.059 | 0.035 | 0.070 | 0.000 | 0.000 | 0.058 | 0.051 | 0.057 | -0.001 | 0.981 |
| S2_r3_count | 0.000 | 0.020 | 0.021 | 0.029 | 0.000 | 0.000 | 0.016 | 0.015 | 0.018 | -0.004 | 0.795 |
| F8_C_min | 0.000 | 0.113 | 0.333 | 0.150 | 0.084 | 0.000 | 0.109 | 0.019 | 0.008 | -0.004 | 0.961 |
| S4_NN_nonarom_count | 0.000 | 0.019 | 0.067 | 0.070 | 0.000 | 0.000 | 0.014 | 0.010 | 0.015 | -0.005 | 0.740 |
| F4_count_Cl | 0.000 | 0.062 | 0.147 | 0.074 | 0.000 | 0.000 | 0.054 | 0.028 | 0.033 | -0.008 | 0.872 |
| F4_count_O | 0.000 | 0.043 | 0.038 | 0.008 | 0.000 | 0.000 | 0.033 | 0.026 | 0.031 | -0.009 | 0.780 |
| S4_OO_count | 0.000 | 0.021 | 0.023 | 0.051 | 0.000 | 0.000 | 0.009 | 0.009 | 0.019 | -0.012 | 0.446 |
| F5_HC_range | 0.000 | 0.238 | 1.021 | 0.622 | 2.168 | 0.221 | 0.224 | 0.096 | 0.098 | -0.014 | 0.941 |
| F4_count_Br | 0.000 | 0.033 | 0.052 | 0.010 | 0.000 | 0.000 | 0.019 | 0.005 | 0.012 | -0.014 | 0.564 |
| F4_count_S | 0.000 | 0.045 | 0.066 | 0.083 | 0.000 | 0.000 | 0.030 | 0.001 | 0.004 | -0.016 | 0.649 |
| F6_ratio_N_C | 0.532 | 0.106 | 0.195 | 0.229 | 0.000 | 0.331 | 0.088 | 0.045 | 0.037 | -0.019 | 0.823 |
| F4_count_C | 0.000 | 0.091 | 0.067 | 0.536 | 0.000 | 0.000 | 0.071 | 0.063 | 0.057 | -0.019 | 0.786 |
| S4_SS_count | 0.000 | 0.086 | 0.045 | 0.015 | 0.000 | 0.000 | 0.066 | 0.033 | 0.050 | -0.020 | 0.764 |
| F4_count_P | 0.000 | 0.053 | 0.064 | 0.077 | 0.028 | 0.000 | 0.028 | 0.004 | 0.006 | -0.024 | 0.537 |
| F4_count_I | 0.532 | 0.037 | 0.103 | 0.127 | 0.000 | 0.110 | 0.012 | 0.007 | 0.022 | -0.026 | 0.313 |
| S4_NO_neutral_single_count | 0.000 | 0.045 | 0.024 | 0.019 | 0.000 | 0.000 | 0.016 | 0.013 | 0.040 | -0.030 | 0.344 |
| F6_ratio_S_C | 0.532 | 0.123 | 0.218 | 0.229 | 0.084 | 0.000 | 0.082 | 0.025 | 0.032 | -0.041 | 0.666 |
| F4_count_H | 0.000 | 0.077 | 0.080 | 0.039 | 0.028 | 0.000 | 0.029 | 0.024 | 0.063 | -0.047 | 0.381 |
| F6_ratio_O_C | 0.000 | 0.112 | 0.115 | 0.051 | 0.535 | 0.000 | 0.063 | 0.017 | 0.019 | -0.048 | 0.567 |
| F6_ratio_P_C | 0.000 | 0.114 | 0.139 | 0.103 | 0.479 | 0.000 | 0.064 | 0.010 | 0.016 | -0.050 | 0.562 |
| F3_rdbe_ge_0 | 0.000 | 0.397 | 0.026 | 0.012 | 0.000 | 0.000 | 0.016 | 0.002 | 0.000 | -0.381 | 0.040 |
| F1_elements_CHNOPS_FClBrI | 0.000 | 0.535 | 0.946 | 2.254 | 0.113 | 0.110 | 0.141 | 0.108 | 0.105 | -0.394 | 0.263 |
| F7_rdbe_max | 0.000 | 0.464 | 0.113 | 2.061 | 0.028 | 0.000 | 0.026 | 0.015 | 0.049 | -0.437 | 0.057 |
| soft_sa_max | 0.000 | 1.009 | 0.415 | 0.021 | 0.056 | 0.000 | 0.338 | 0.297 | 0.914 | -0.672 | 0.334 |
| F2_even_electron_formula | 0.000 | 1.691 | 1.371 | 1.208 | 0.000 | 0.000 | 0.134 | 0.000 | 0.000 | -1.557 | 0.080 |
| S1_neutral_single_closed_shell | 0.000 | 2.192 | 1.615 | 1.611 | 0.000 | 0.000 | 0.126 | 0.000 | 0.495 | -2.065 | 0.058 |

#### Q9 table E: NP67 structures new to the pool within +/-5 ppm of each dev-panel molecule (sample counts x 32.94)

| panel | set | n_targets | median | q25 | q75 | mean | pct_targets_zero |
|---|---|---|---|---|---|---|---|
| P5 | new | 3551 | 1120.0 | 296.5 | 3393.1 | 2877.8 | 3.6 |
| P5 | new & generous | 3551 | 1120.0 | 296.5 | 3393.1 | 2869.7 | 3.7 |
| P5 | new & tight | 3551 | 1087.1 | 263.5 | 3360.1 | 2816.6 | 4.2 |
| P5 | new & generous & soft NP (q9999) | 3551 | 1120.0 | 296.5 | 3393.1 | 2867.7 | 3.7 |
| P5 | new & tight & soft NP+SA (q999) | 3551 | 1054.2 | 263.5 | 3294.2 | 2799.2 | 4.2 |
| P6 | new | 906 | 922.4 | 362.4 | 2306.0 | 2242.6 | 2.4 |
| P6 | new & generous | 906 | 922.4 | 362.4 | 2297.7 | 2235.7 | 2.4 |
| P6 | new & tight | 906 | 856.5 | 329.4 | 2174.2 | 2194.2 | 2.5 |
| P6 | new & generous & soft NP (q9999) | 906 | 922.4 | 362.4 | 2297.7 | 2234.7 | 2.4 |
| P6 | new & tight & soft NP+SA (q999) | 906 | 856.5 | 329.4 | 2174.2 | 2181.3 | 2.5 |


### Inferences
- Hard chemistry bounds are a validity filter for a generator (no salts, radicals, metals, forbidden groups or impossible formulas), not a crowding control. NP67's crowding of about 900-1,100 new structures per 5 ppm window survives them almost intact, because NP67 learned COCONUT's formula and size distribution.
- Pruning that matters for crowding must come from learned priors over motifs that separate generated from natural structures (4-membered and medium rings, oxetane, cyclobutene, C-F), or from spectrum-based ranking.
- The motif-presence shares in question 5 give the base rates such a prior would need.

### Gaps
- No bound here was evaluated against the hidden test. The out-of-sample checks are P1 (n = 188) and the two dev panels.
- The crowding figure is a sample estimate. At the medians it rests on about 34 (P5) and 28 (P6) sampled structures per window, so the Poisson noise per window is about 17-19 %. It is a median over targets, not a full-library count.
