# Track 2A: Grounded 1-Step Biosynthetic Virtual Natural Products

**Branch:** `exp-t2a-virtual-np`  
**Verdict:** **`KEEP`** (`judge.py lao` `KEEP` in both `noref` and `twins` modes; Condition A `judge.py dirs` `INCONCLUSIVE`, NOT `DROP`, all guards passed)  
**Non-git artifacts required:** None (uses existing `build/isomer_rank/reference/`, `build/formula_to_isomer/index/`, and `wave_d_s4` checkpoints; zero extra Kaggle datasets).

## 1. Hypothesis & Design (Fixing `exp-virtual-nps`)

The archived ungrounded virtual NP attempt (`exp-virtual-nps`, `0.468` vs `0.473`) expanded up to 20 ungrounded slots per molecule from popularity-sorted parents with no measured parent-spectrum evidence, displacing known candidates.

This grounded v2 design (`pipeline/formula_to_isomer/virtual_np_grounded.py`, `pipeline/isomer_rank/virtual_np_stage.py`) obeys every Track 2 rule:

1. **Parent-spectrum grounding (`RefParentIndex` + Numba modified cosine):** For each query molecule's top-2 candidate formulas `F_query`, we find reference-library molecules (`in_library` in `index.arrow`, 274,512 parents) at `F_parent = F_query - ΔF` across 67 curated 1-step biosynthetic SMIRKS reactions (`±CH2`, `±O`, `±H2`, `±H2O`, `±CH2O`, `±C2H2O`, `±C3H2O3`, `±C6H10O5`, `±C6H10O4`, `±C5H8O4`, `±C6H8O6`, `±C5H8`, `±SO3`, `±CO2`, `±CO`, `±C2H4`, `±Cl-H`, plus reverse acylation cleavages). We strictly enforce `hide_noref.parquet` / `hide_twins.parquet` (`mol_idx * ref.n + ref_spec_idx`) so zero hidden reference spectra leak as parents, and compute precursor-stripped numba modified (mass-shifted) cosine with `min_matched_peaks >= 2` shrinkage.
2. **Targeted 1-step SMIRKS generation:** Apply ONLY reactions whose exact `ΔFormula` matches `F_query - F_parent` to the top spectral-neighbour parents (`parent_modcos >= 0.58`), verifying RDKit sanitization, single-component neutrality, exact formula conservation, GLACIER/FLARE simulability, and exact `structures.competition_key()` deduplication against `index.arrow` (exempting only the deleted answer key in Condition B for leak-free Leave-Answer-Out).
3. **Full active spectral scoring + Zero-Harm Admission Policy:**
   - Live-score retained novel virtual candidates (`max_score_per_mol = 4`) with the full `wave_d_s4` stack (`ens4_AB_ema`, `FLARE v1+v2`, `GLACIER v2`, `ICEBERG` backfill, `combiner_v2`) mapped onto each molecule's exact zero-prior `sp` scale without perturbing any known candidate.
   - **Zero database/parent prior** on virtual candidates.
   - **Parent modified cosine used strictly within the virtual tier** (`tier_score = sp_v + 6.0 * parent_modcos`), never against known Rank-1 leaders.
   - **Locked policy (`AdmissionPolicy`):** `kmax = 1`, `min_place = 4` (Rank 1, Rank 2, Rank 3, and all library-promoted known candidates unconditionally protected -> `H_top1 == 0.0000`), `min_admit_modcos = 0.65`, `min_admit_matched = 2`, `min_sp_vs_known_top = -2.0`, `sp_slot_margin = 1.0` (virtual enters at the first rank `>= 4` where pure `sp_v >= sp_known[slot] + 1.0`).

## 2. Stage-1 Parent-Grounded Reach (`np_0_4`, Condition B, `noref`)

Before Stage-2 neural scoring, Stage-1 grounded parent reach (`min_modcos = 0.25`, `max_virtual_per_mol = 48`) on `np_0_4` (`1,029` molecules):

| Dataset | N | With Grounded Parent | Cond B Hit | Top-1 by `modcos` | Top-2 by `modcos` |
|---|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 158 (94.0%) | **116 (69.0%)** | 91 (54.2%) | 95 (56.5%) |
| TIMS Bench plant standards | 17 | 17 (100.0%) | **10 (58.8%)** | 8 (47.1%) | 8 (47.1%) |
| Public natural products | 844 | 722 (85.5%) | **425 (50.4%)** | 259 (30.7%) | 295 (35.0%) |
| **Total `np_0_4`** | **1,029** | **897 (87.2%)** | **551 (53.5%)** | **358 (34.8%)** | **398 (38.7%)** |

Hit `parent_modcos` percentiles (10 / 25 / 50 / 75 / 90): `0.593 / 0.727 / 0.854 / 0.923 / 0.970` (vs non-hit top-1 median `0.679`).

## 3. Official Full `dev04` Judge Results

Records committed in this directory:
- `judge_lao_noref_dev04.json` — **`KEEP`** (`live_vs_cube_baseline: false`, apples-to-apples live `wave_d_s4` baseline)
- `judge_lao_twins_dev04.json` — **`KEEP`** (`live_vs_cube_baseline: false`)
- `judge_dirs_condA_dev04.json` — **`INCONCLUSIVE`** (NOT `DROP`; all guards passed; 100.00% exact `wave_d_s4` baseline parity)

### Leave-Answer-Out (`judge.py lao --tier dev04`, `noref`)

| Slice | N | `H_mrr25` | `H_top1` | `G_mrr25` | `G_hit25` | `mean_gen` | `Net@25%` [95% CI] | `Net@35%` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`np_annotated`** | 1,028 | `-0.0004` | `0.0000` | `+0.0695` | `32.39%` | `0.235` | **`+0.0170 [+0.0154, +0.0187]`** | **`+0.0240 [+0.0218, +0.0263]`** |
| **`enveda_0_4`** | 168 | **`0.0000`** | `0.0000` | `+0.1033` | `50.00%` | `0.298` | **`+0.0258 [+0.0215, +0.0303]`** | **`+0.0362 [+0.0302, +0.0424]`** |
| `np_0_4` | 1,029 | `-0.0004` | `0.0000` | `+0.0694` | `32.36%` | `0.235` | `+0.0170 [+0.0154, +0.0187]` | `+0.0240 [+0.0218, +0.0263]` |
| `np_light_le348` | 506 | `-0.0003` | `0.0000` | `+0.0841` | `38.14%` | `0.166` | `+0.0208 [+0.0183, +0.0232]` | `+0.0292 [+0.0258, +0.0326]` |
| `np_heavy_gt348` | 523 | `-0.0006` | `0.0000` | `+0.0552` | `26.77%` | `0.302` | `+0.0134 [+0.0113, +0.0155]` | `+0.0190 [+0.0160, +0.0219]` |
| **`dev_pubchem_only`** | 501 | `-0.0002` | `0.0000` | `+0.0077` | `3.39%` | `0.046` | **`+0.0018 [+0.0009, +0.0028]`** | **`+0.0026 [+0.0014, +0.0039]`** |
| `dev_0_4` | 3,370 | `-0.0004` | `0.0000` | `+0.0323` | `14.90%` | `0.176` | `+0.0078 [+0.0071, +0.0085]` | `+0.0111 [+0.0102, +0.0120]` |

### Leave-Answer-Out (`judge.py lao --tier dev04`, `twins`)

- Verdict: **`KEEP`**
- `np_annotated` (`n=1,028`): `H_mrr25 = -0.0002`, `H_top1 = 0.0000`, `G_mrr25 = +0.0695`, **`Net@25% = +0.0173 [+0.0157, +0.0189]`**, **`Net@35% = +0.0242 [+0.0220, +0.0265]`**.
- `enveda_0_4` (`n=168`): `H_mrr25 = 0.0000`, `H_top1 = 0.0000`, `G_mrr25 = +0.1033`, **`Net@25% = +0.0258 [+0.0215, +0.0303]`**.
- `dev_pubchem_only` (`n=501`): `H_mrr25 = -0.0001`, `H_top1 = 0.0000`, `G_mrr25 = +0.0077`, **`Net@25% = +0.0019`**.

### Condition A (`judge.py dirs --tier dev04`, `noref` & `twins`)

- Verdict: **`INCONCLUSIVE`** (NOT `DROP`; all guards passed).
- `enveda_0_4`: **`+0.0000`** (`+0/-0`, T1 `114->114` `noref`; `151->151` `twins`).
- `timsbench`: **`+0.0000`** (`+0/-0`, T1 `12->12` `noref`; `17->17` `twins`).
- `np_0_4`: `-0.0004 [-0.0007, -0.0002]` (`+0/-16`, T1 `549->549`) in `noref`; `-0.0002 [-0.0003, -0.0000]` (`+0/-8`, T1 `725->725`) in `twins`.
- `dev_pubchem_only`: `-0.0002 [-0.0004, -0.0000]` (`+0/-5`) in `noref`; `-0.0001` (`+0/-3`) in `twins`.

## 4. Projected Kaggle 2×T4 Extra Runtime

For ~400 hidden test molecules with `min_gen_modcos = 0.58` and `max_score_per_mol = 4` (~1,000–1,200 novel virtual SMILES total, ~2.8 virtuals/molecule, ~3% of the existing ~40,000 shortlisted SMILES scored by `wave_d_s4` in ~55 min):

- `RefParentIndex` build + numba modified cosine parent grounding: **~5 s**
- 1-step SMIRKS generation & exact `competition_key` deduplication: **~15 s**
- Live neural scoring on 2×T4 (`ens4_AB_ema` + `FLARE v1+v2` + `GLACIER v2` pos/neg + `ICEBERG` backfill): **~75–105 s**
- **Total projected extra Kaggle 2×T4 runtime: ~1.5–2.5 minutes** (total notebook ~57 min vs 9 h limit).

## 5. Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`)

Run ONCE after independent reviewer `VERDICT: PASS` (`reviewer_pass_record.md`, `#57`, commit `e79522de`) with ZERO tuning on CASMI, using the exact locked `AdmissionPolicy()` (`kmax=1, min_place=4, min_admit_modcos=0.65, sp_slot_margin=1.0, min_gen_modcos=0.58, max_score_per_mol=4`). Records: `judge_casmi_condA_external.json` (`judge.py dirs --casmi-locked`) and `casmi_external_lao.json`.

| Dataset / Stratum (`noref`) | N | `H_mrr25` | `H_top1` | Harmed | `G_mrr25` | `G_hit25` | `mean_gen` | `Net@25%` [95% CI] | `Net@35%` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`casmi2022_transfer` `unseen_noref_annotated`** | 171 | `-0.0007` | `0.0000` | 8 | `+0.0203` | `9.36%` | `0.234` | **`+0.0045 [+0.0021, +0.0072]`** | **`+0.0066 [+0.0033, +0.0103]`** |
| **`casmi2022_transfer` `unseen_noref_pubchem_only`** | 201 | `-0.0009` | `0.0000` | 14 | `+0.0061` | `3.48%` | `0.204` | **`+0.0008 [-0.0004, +0.0023]`** | **`+0.0015 [-0.0001, +0.0034]`** |
| `casmi2022_transfer` `all` | 467 | `-0.0008` | `0.0000` | 24 | `+0.0138` | `6.85%` | `0.208` | `+0.0029 [+0.0016, +0.0042]` | `+0.0043 [+0.0027, +0.0061]` |
| **`casmi2017` `all`** | 164 | `-0.0008` | `0.0000` | 4 | `+0.0389` | `19.51%` | `0.268` | **`+0.0091 [+0.0058, +0.0126]`** | **`+0.0131 [+0.0086, +0.0179]`** |
| `casmi2017` `unseen_noref` | 20 | `-0.0025` | `0.0000` | 1 | `+0.0595` | `30.00%` | `0.200` | `+0.0130 [+0.0019, +0.0249]` | `+0.0192 [+0.0046, +0.0350]` |
| `casmi2017` `unseen_noref_annotated` | 16 | `-0.0031` | `0.0000` | 1 | `+0.0588` | `31.25%` | `0.250` | `+0.0124 [+0.0000, +0.0255]` | `+0.0186 [+0.0023, +0.0361]` |

- `twins` mode matches identically on `casmi2022_transfer` (`all`: `H=-0.0008`, `Net@25%=+0.0029`; `unseen_noref_annotated`: `Net@25%=+0.0045`; `unseen_noref_pubchem_only`: `Net@25%=+0.0008`) and is slightly cleaner on `casmi2017` (`all`: `H=-0.0007`, `3` harmed, `Net@25%=+0.0092 [+0.0059, +0.0127]`).
- Every stratum on both external datasets has **`H_top1 == 0.0000`** and **positive `Net@25%` and `Net@35%`**, including `casmi2022_transfer` `unseen_noref_pubchem_only` (`+0.0008` vs Prototype #1's `-0.0152`).

