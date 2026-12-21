# Wave 2-C: Targeted Glycoside / Acyl-Conjugate & Core Recombination (`exp-w2-glyco-recomb`)

**Verdict:** **`KEEP`** (stacked on `deep_reach`, **`0 CU`**, **0 CASMI reads**) — Official `judge.py lao --tier dev04` **`KEEP`** in BOTH `noref` and `twins` (`live_vs_cube_baseline: false`, apples-to-apples live `wave_d_s4_t1a` baseline); Condition A `judge.py dirs --tier dev04` **`INCONCLUSIVE`** (NO `DROP`, all guards passed); **strictly beats vanilla `deep_reach` on every slice** (`np_0_4` paired bootstrap `+0.00040 [+0.00007, +0.00076]`, `95% CI > 0`, `d_H = 0.0000`, `dev_0_4 +0.00028 [+0.00009, +0.00047]`, `95% CI > 0`, `np_heavy_gt348 +0.0005`, `dev_pubchem_only +0.0008`).

**Branch:** `exp-w2-glyco-recomb`  
**Baseline:** `wave_d_s4_t1a` (`0.486` public board) and `deep_reach` (`exp-w1-t3-deep-reach`)  
**Compute:** `0 CU` (CPU-only: `2,429` unique pairs across `dev04`, `2,193` uncached vs `deep_reach`, scored locally under `nice -n 10`, `processes=5`, `OMP_NUM_THREADS=1`).  
**Strict CASMI Lock:** Evaluated strictly on unseen dev folds `0–4`. Zero reads of `CASMI 2022 transfer` or `CASMI 2017`.

---

## 1. Architecture & Zero-Harm Design

Implemented in [`pipeline/formula_to_isomer/glyco_recomb.py`](../../formula_to_isomer/glyco_recomb.py) (zero imports from `pipeline.results.*` or `legacy-pipeline/`):
1. **MS2 Diagnostic Conjugate Evidence (`detect_ms2_conjugate_evidence`)**: Detects exact sugar, disaccharide, and phenolic/aliphatic acyl neutral losses (`precursor - mz ≈ ΔM`) and diagnostic product ions (`m/z 147.044` coumaroyl, `163.039` caffeoyl, `177.055` feruloyl, `207.065` sinapoyl, `153.018` galloyl, `191.056` quinate, etc.) directly from query MS2 spectra. Used strictly for intra-generated prioritization (NEVER against known candidates).
2. **Parent-Grounded Conjugate Recombination (`glyco_parent`)**: Searches `RefParentIndex` (strictly honoring `hide_{mode}.parquet` and Condition B `excluded_parent_keys_by_mol`) across 68 curated conjugate SMIRKS + prenyl-glycoside combos covering acylated hexoses (`malonyl/acetyl/galloyl/coumaroyl/caffeoyl/feruloyl/sinapoyl/benzoyl/sulfate-hexose`), disaccharides (`rutinoside`, `neohesperidoside`, `gentiobioside`, `sophoroside`, `primeveroside`, `sambubioside`, `dideoxyhexoside`, `hex-glucuronide`, `dipentoside`), forward O/N phenolic & aliphatic acylations (`coumaroyl`, `caffeoyl`, `feruloyl`, `sinapoyl`, `galloyl`, `benzoyl`, `cinnamoyl`, `p-hydroxybenzoyl`, `vanilloyl`, `syringoyl`, `tigloyl`, `isobutyryl`, `isovaleryl`, `propionyl`, `succinyl`), quinate/shikimate esters, forward C/N-glycosylation, and geranylation.
3. **Top-5 Known Core Sugar/Acyl Site Migration (`glyco_core`)**: De-glycosylates / de-acylates Top-5 Condition B known seeds to recover the aglycone/core and re-attaches the cleaved sugar/acyl group across all other chemically valid `OH/NH/COOH/C` sites (`ΔF = 0` whole-conjugate positional isomers unreachable by single-atom `regio_gen`), pre-filtered by `ens4_AB_ema`.
4. **Zero-Harm Allocator (`run_dev04_eval.py`)**: Enforces all Track 2 / `graveyard.jsonl` invariants unconditionally: `1 <= kmax <= 2`, places `1..3` AND all library-promoted rows unconditionally protected (`H_top1 == 0.0000`), `prior == 0.0`, `parent_modcos`/`ms2_support`/`route_weight` intra-generated only, exact `combiner_v2` `sp_plus_f` admission & `spectral_insert` placement.

---

## 2. Stage-1 Condition B Reach & Disjoint Lift vs `deep_reach` (`np_0_4`, `noref`, `N = 1,055`)

Record: [`stage1_reach_np04.json`](stage1_reach_np04.json) (script: [`stage1_reach.py`](stage1_reach.py)).

| Dataset | `N` | `glyco_parent` | `glyco_core` | **`glyco_union`** | `deep_reach` S1 | **Disjoint vs `deep_reach` S1** | **New S1 Union** | **Disjoint vs `deep_reach` S2 (`mB`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` | 171 | 16 | 18 | `28 (16.4%)` | `145 (84.8%)` | `+0` | `145 (84.8%)` | **`+5`** |
| `timsbench_plant_standards` | 17 | 2 | 1 | `3 (17.6%)` | `11 (64.7%)` | `+0` | `11 (64.7%)` | `+0` |
| `public_natural_products` | 867 | 57 | 94 | `131 (15.1%)` | `583 (67.2%)` | **`+9`** (`+5` parent, `+4` core) | **`592 (68.3%)`** | **`+46`** |
| **Total `np_0_4`** | **1,055** | **75** | **113** | **`162 (15.4%)`** | **`739 (70.0%)`** | **`+9`** (`+5` parent, `+4` core) | **`748 (70.9%)`** | **`+51`** |

Disjoint Stage-1 rescues over `deep_reach` by reaction: `migrate_hexose` (3), `n_cinnamoylation` (1), `o_coumaroyl_hexosylation` (1), `o_galloyl_hexosylation` (1), `o_sinapoylation` (1), `o_decinnamoylation` (1), `migrate_acetyl` (1).

---

## 3. Official Full `dev04` Stage-2 Judge Results (`live_vs_cube_baseline: false`)

Committed records:
- **Stacked (`deep_reach + glyco_recomb`)**: [`judge_lao_stacked_noref_dev04.json`](judge_lao_stacked_noref_dev04.json) (**`KEEP`**), [`judge_lao_stacked_twins_dev04.json`](judge_lao_stacked_twins_dev04.json) (**`KEEP`**), [`judge_dirs_stacked_condA_dev04.json`](judge_dirs_stacked_condA_dev04.json) (**`INCONCLUSIVE`**, all guards passed), [`paired_vs_deep_reach.json`](paired_vs_deep_reach.json).
- **Standalone (`glyco_recomb` only)**: [`judge_lao_standalone_noref_dev04.json`](judge_lao_standalone_noref_dev04.json) (`INCONCLUSIVE`, `H_mrr25 = 0.0000` on all NP slices, `np_annotated Net@25% = +0.0020`, `enveda_0_4 +0.0035`), [`judge_lao_standalone_twins_dev04.json`](judge_lao_standalone_twins_dev04.json), [`judge_dirs_standalone_condA_dev04.json`](judge_dirs_standalone_condA_dev04.json) (`INCONCLUSIVE`, `+0/-0` on all NP slices).

### 3.1 Stacked `deep_reach + glyco_recomb` vs Vanilla `deep_reach` (`judge.py lao --tier dev04`, `noref`)

| Slice (`dev04`, `noref`) | `N` | `H_mrr25` | `H_top1` | `G_hit25` | `mean_gen` | **Stacked `Net@25%` [95% CI]** | **Stacked `Net@35%`** | Vanilla `deep_reach` `Net@25%` | **Delta vs `deep_reach`** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`np_annotated`** | 1,028 | `-0.0005` | `0.0000` | `36.67%` | `0.426` | **`+0.0192 [+0.0176, +0.0209]`** | **`+0.0271`** | `+0.0189` | **`+0.0003`** (`+0.78 pp`) |
| **`enveda_0_4`** | 168 | **`0.0000`** | `0.0000` | `55.95%` | `0.464` | **`+0.0294 [+0.0251, +0.0338]`** | **`+0.0412`** | `+0.0289` | **`+0.0005`** (`+0.59 pp`) |
| **`dev_pubchem_only`** | 501 | `-0.0003` | `0.0000` | `6.59%` | `0.166` | **`+0.0037 [+0.0024, +0.0050]`** | **`+0.0052`** | `+0.0029` | **`+0.0008`** (`+1.20 pp`) |
| `np_heavy_gt348` | 523 | `-0.0006` | `0.0000` | `33.27%` | `0.570` | `+0.0164 [+0.0142, +0.0187]` | `+0.0232` | `+0.0159` | **`+0.0005`** (`+1.15 pp`) |
| `dev_0_4` | 3,370 | `-0.0007` | `0.0000` | `18.01%` | `0.356` | `+0.0092 [+0.0085, +0.0100]` | `+0.0132` | `+0.0090` | **`+0.0002`** (`+0.56 pp`) |

- **Paired Bootstrap (`paired_vs_deep_reach.json`, 10,000 resamples):**
  - `np_0_4`: **`+0.00040 [+0.00007, +0.00076]`** (`95% CI > 0`, `+0.85 pp` Hit@25, `+12/-3` hits, **`d_H = 0.00000`**)
  - `dev_0_4`: **`+0.00028 [+0.00009, +0.00047]`** (`95% CI > 0`, `+0.59 pp` Hit@25, `+26/-6` hits)
  - `enveda_0_4`: **`+0.00048 [-0.00012, +0.00135]`** (`+0.58 pp` Hit@25, `+2/-1` hits, **`d_H = 0.00000`**)
- **`twins` Mode (`KEEP`):** `np_annotated` `+0.0194 [+0.0178, +0.0211]` (`+0.0004` vs `deep_reach`), `enveda_0_4` `+0.0294 [+0.0252, +0.0338]` (`H=0.0000`), `dev_pubchem_only` `+0.0037 [+0.0024, +0.0050]` (`+0.0007`).

---

## 4. Locked External CASMI Check (Single Read After `rev-glyco-recomb` `PASS`, Zero Tuning)

Executed **once** on `CASMI 2022 transfer` (`n=467`) and `CASMI 2017` (`n=164`) using the exact locked `dev04` policy (`kmax=2, min_place=4, protect_top_m=2, prior=0.0`) after fresh read-only reviewer `rev-glyco-recomb` `VERDICT: PASS` ([`reviewer_pass_pre_casmi.md`](reviewer_pass_pre_casmi.md)). Scored `932` net-new uncached CASMI pairs locally on CPU (`0 CU`; `687` CASMI 2022 + `245` CASMI 2017).

Records: [`casmi_external_lao.json`](casmi_external_lao.json), [`judge_casmi_condA_external.json`](judge_casmi_condA_external.json).

- **CASMI 2017 (`n=164`):**
  - `all` (`noref`): `H=-0.0020`, **`H_top1=0.0000`** (`96->96`), `G_hit25=12.80%` (vs `deep_reach` `12.20%`), **`Net@25%=+0.0049 [+0.0024, +0.0075]`**, **`Net@35%=+0.0076 [+0.0042, +0.0114]`** | paired vs `deep_reach`: **`+0.0004 [+0.0000, +0.0011]`**.
  - `all` (`twins`): `H=-0.0006`, **`H_top1=0.0000`** (`106->106`), `G_hit25=12.80%`, **`Net@25%=+0.0059 [+0.0032, +0.0088]`**, **`Net@35%=+0.0085 [+0.0049, +0.0125]`** | paired vs `deep_reach`: **`+0.0004 [+0.0000, +0.0011]`**.
  - `unseen_noref` (`n=20`): **`H=0.0000`**, **`H_top1=0.0000`** (`8->8`), `G_hit25=10.00%`, `Net@25%=+0.0063 [0.0000, +0.0156]`.
- **CASMI 2022 transfer (`n=467`, Orbitrap cross-instrument, `noref` & `twins`):**
  - `all`: `H=-0.0019`, **`H_top1=0.0000`** (`184->184` noref / `194->194` twins), `G_hit25=3.85%`, **`Net@25%=+0.0002 [-0.0008, +0.0012]`**, `Net@35%=+0.0010 [-0.0001, +0.0023]` | paired vs `deep_reach`: `+0.0001 [-0.0003, +0.0005]`.
  - `annotated` (`n=249`): `H=-0.0017`, **`H_top1=0.0000`**, `G_hit25=4.42%`, **`Net@25%=+0.0007 [-0.0006, +0.0021]`**, **`Net@35%=+0.0017 [+0.0001, +0.0035]`** | paired vs `deep_reach`: `+0.0002 [-0.0001, +0.0006]`.
  - `unseen_noref_annotated` (`key172`, `n=171`): `H=-0.0023`, **`H_top1=0.0000`** (`72->72`), `G_hit25=3.51%` (vs `deep_reach` `2.92%`), **`Net@25%=+0.0001 [-0.0014, +0.0019]`** | paired vs `deep_reach`: **`+0.0003 [+0.0000, +0.0009]`**.
  - `unseen_noref_pubchem_only` (`pubchem_201`, `n=201`): `H=-0.0025`, **`H_top1=0.0000`** (`50->50`), `Net@25%=-0.0006 [-0.0021, +0.0009]` | paired vs `deep_reach`: `-0.0001 [-0.0008, +0.0007]`.
- **Cond A `judge.py dirs` (`judge_casmi_condA_external.json`):** `H_top1 == 0.0000` and `hit25` 100% preserved (`0.8330` CASMI 2022, `0.9451` CASMI 2017) across every stratum.

---

## 5. Projected Kaggle `2× T4` Extra Runtime (400 Test Molecules)

Only `2,193` net-new uncached pairs across `3,370` `dev04` molecules (~`0.65` pairs/mol -> ~`260` extra SMILES for 400 hidden test molecules), adding **`< 30 seconds`** total runtime on `2× T4` with zero extra Kaggle datasets.
