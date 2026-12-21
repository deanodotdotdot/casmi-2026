# Track 1C: Confidence-Gated, Biosynthetic-Delta-Verified Batch Molecular Networking + UNIQ

**Verdict:** `KEEP` (official `judge.py cube --tier dev04` vs `wave_d_s4_t1a`)  
**Branch:** `exp-w1-t1c-delta-net`  
**Module:** [`pipeline/isomer_rank/batch_delta_net.py`](../../isomer_rank/batch_delta_net.py)  
**Tests:** [`pipeline/tests/test_batch_delta_net.py`](../../tests/test_batch_delta_net.py)  
**Official judge record:** [`judge_cube_dev04.json`](judge_cube_dev04.json)  
**Ablations & 5-fold OOF CV record:** [`ablations_and_oof.json`](ablations_and_oof.json) (`run_ablations.py`)  
**Compute:** `0` GPU CU (CPU-only); **0 CASMI reads** (strictly dev folds 0–4).

## 1. Hypothesis & Design (Why This Differs from 17 Nov `batch_term.py`)

The archived 17 November `batch_term.py` propagated every batch neighbor's Place-1 candidate unconditionally using linear Morgan Tanimoto (`T^1`) and modified entropy similarity on the older `0.420` pipeline. On the current champion `wave_d_s4_t1a` (`0.486`), that unconditional design actually **hurts** (`np_0_4 noref = -0.0003`, `enveda_0_4 = -0.0045`, `twins = -0.0003`, `dev_pubchem_only = -0.0002`) because noisy Place-1 leaders corrupt neighbors and linear Tanimoto rewards too many generic same-formula isomers.

Our Track 1C redesign (`batch_delta_net.py`, `RECOMMENDED_CONFIG`) introduces five concrete changes:

1. **Strict batch isolation (zero cross-batch / cross-split / ground-truth leakage):**
   - `enveda_natural_products` (171 mols): 1 isolated batch.
   - `timsbench_plant_standards` (17 mols): 1 isolated batch.
   - `public_natural_products` (866 mols): 23 strictly isolated batches partitioned by `source_studies`.
   - `gnps_timstof_stress` (2,336 mols): 6 strictly isolated deterministic batches of `<= 400` molecules.
   - Zero cross-dataset links, zero cross-split links, zero reading of `is_answer`, and bit-for-bit permutation-invariant ordering.
2. **Confidence-gated batch anchors (`anchor_mode="nolib_conf"`):** Only batch neighbors `B` with high library-off neural confidence (`p1(B) >= 0.70`, `margin(B) >= 1.0`, weighted by `p1(B)`) act as anchors. On `wave_d_s4_t1a`, these anchors have **92.6%–97.2% Place-1 precision** in `noref` and **94.6%–100.0%** in `twins`, preventing false-positive library promotions or uncertain neural guesses from corrupting neighbors.
3. **Modified cosine + sharp Tanimoto + exact biosynthetic `ΔFormula` verification:**
   - Within-batch spectral pairs require `modcos >= 0.50`, `>= 4` matched peaks, same polarity, `|Δm| <= 200 Da`.
   - Candidate similarity uses squared Morgan Tanimoto (`T^2`) multiplied by `1 + 1.0 * I(exact biosynthetic ΔFormula match within 0.02 Da)` over the 42 curated biosynthetic deltas (41 1-step natural-product deltas from `virtual_np_grounded.CURATED_REACTIONS` + `0`-delta isomer), pooled over top-3 anchors and log-ratio centered within each formula.
4. **Query Place-1 protection (`query_max_p1 = 0.90`) & zero library override:** Queries that already have `p1 > 0.90` are left untouched to protect high-confidence Place-1 predictions, `lib_sim`/`lib_cut` are never modified, and spectral-to-prior shrinkage is strictly `0%`.
5. **Single non-negative weight fitted by 5-fold OOF CV on `np_0_4` only:** Every fold (`0, 1, 2, 3, 4`) independently selected `w_tan = 1.0` (`w_struct = 0.0`), yielding OOF `np_0_4 noref = +0.0028` (`+15 / -5`). Explicit 1-step SMIRKS + Murcko scaffold additive terms (`w_struct`) and `UNIQ` Place-1 collision resolution (`enable_uniq`) were cleanly ablated and left OFF.

## 2. Official `judge.py cube --tier dev04` Results vs `wave_d_s4_t1a`

Command:
```bash
.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 \
  --baseline wave_d_s4_t1a --preset wave_d_s4_t1a \
  --hook pipeline.isomer_rank.batch_delta_net:cube_hook_recommended \
  --out-json pipeline/results/track1c_delta_network/judge_cube_dev04.json \
  --branch exp-w1-t1c-delta-net --track track1
```

**Verdict:** `KEEP` — `NP04 noref +0.0028, Enveda +0.0022, Dev04 +0.0025, all guards pass` (10,000-rep paired bootstrap 95% CIs):

| Slice | N | `noref` Diff [95% CI] (`+/-`, T1) | `twins` Diff [95% CI] (`+/-`, T1) | `nolib` Diff [95% CI] (`+/-`, T1) |
|---|---:|---|---|---|
| `np_0_4` | 1,029 | **`+0.0028`** `[-0.0002, +0.0060]` (`+15/-5`, 596→601) | **`+0.0018`** `[-0.0003, +0.0041]` (`+10/-3`, 726→729) | **`+0.0026`** `[-0.0008, +0.0062]` (`+15/-6`, 682→687) |
| `enveda_0_4` | 168 | **`+0.0022`** `[-0.0089, +0.0141]` (`+3/-1`, 124→125) | **`+0.0062`** `[+0.0000, +0.0153]` (`+3/-0`, 151→153) | **`+0.0022`** `[-0.0089, +0.0141]` (`+3/-1`, 141→142) |
| `timsbench` | 17 | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`, 14→14) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`, 17→17) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`, 15→15) |
| `public_np_0_4` | 844 | **`+0.0030`** `[+0.0003, +0.0061]` (`+12/-4`, 458→462) | `+0.0009` `[-0.0011, +0.0032]` (`+7/-3`, 558→559) | `+0.0028` `[-0.0007, +0.0065]` (`+12/-5`, 526→530) |
| `gnps_0_4` (guard) | 2,341 | **`+0.0024`** `[+0.0008, +0.0041]` (`+53/-22`, 1235→1243) | **`+0.0024`** `[+0.0008, +0.0042]` (`+51/-20`, 1351→1359) | **`+0.0025`** `[+0.0005, +0.0045]` (`+57/-27`, 1327→1335) |
| `dev_0_4` | 3,370 | **`+0.0025`** `[+0.0011, +0.0041]` (`+68/-27`, 1831→1844) | **`+0.0022`** `[+0.0010, +0.0036]` (`+61/-23`, 2077→2088) | **`+0.0025`** `[+0.0008, +0.0043]` (`+72/-33`, 2009→2022) |
| `dev_pubchem_only` | 501 | **`+0.0010`** `[-0.0009, +0.0036]` (`+8/-3`, 307→308) | **`+0.0015`** `[-0.0000, +0.0040]` (`+7/-1`, 359→360) | **`+0.0014`** `[-0.0007, +0.0040]` (`+9/-3`, 318→319) |
| `np_cho` | 717 | **`+0.0038`** `[-0.0004, +0.0083]` (`+14/-5`, 348→353) | `+0.0023` `[-0.0006, +0.0055]` (`+9/-3`, 447→450) | `+0.0035` `[-0.0013, +0.0086]` (`+14/-6`, 416→421) |
| `np_chno` | 277 | `+0.0006` `[+0.0000, +0.0018]` (`+1/-0`, 222→222) | `+0.0006` `[+0.0000, +0.0018]` (`+1/-0`, 249→249) | `+0.0006` `[+0.0000, +0.0018]` (`+1/-0`, 240→240) |

## 3. Component Ablations & UNIQ Audit

From [`ablations_and_oof.json`](ablations_and_oof.json) (strictly isolated batches):

| Ablation | `np_0_4` `noref` (`+/-`) | `enveda_0_4` `noref` | `np_0_4` `twins` | `gnps_0_4` `noref` | `dev_pubchem_only` `noref` |
|---|---:|---:|---:|---:|---:|
| `A1` Old unconditional `T^1` (17 Nov style) | `-0.0003` (`+16/-15`) | `-0.0045` | `-0.0003` | `+0.0030` | `-0.0002` |
| `A2` Confidence-gated `T^1`, no ΔFormula | `+0.0013` (`+10/-6`) | `-0.0013` | `+0.0009` | `+0.0018` | `-0.0009` |
| `A2b` Confidence-gated `T^2` + ΔFormula boost (`entropy`) | `+0.0023` (`+11/-7`) | `+0.0017` | `+0.0013` | `+0.0023` | `+0.0004` |
| `A4a` 1-step SMIRKS only (`w_tan=0`) | `+0.0004` (`+3/-1`) | `-0.0010` | `+0.0010` | `+0.0002` | `+0.0000` |
| `A4b` Murcko scaffold only (`w_tan=0`) | `-0.0006` (`+0/-1`) | `-0.0040` | `+0.0000` | `+0.0007` | `+0.0007` |
| `A6a` Confidence-gated `T^2` + ΔFormula boost (`modcos`) | `+0.0028` (`+15/-6`) | `+0.0022` | `+0.0017` | `+0.0026` | `+0.0008` |
| **`RECOMMENDED` (`modcos`, `query_max_p1=0.90`, `w_tan=1.0`)** | **`+0.0028` (`+15/-5`)** | **`+0.0022`** | **`+0.0018`** | **`+0.0024`** | **`+0.0010`** |
| `A8a` UNIQ only (`penalty=0.5`, `gap=1.5`) | `-0.0002` (`+1/-1`) | `+0.0000` | `-0.0002` | `-0.0003` | `+0.0000` |
| `A8b` UNIQ only (`penalty=1.5`, `gap=1.5`) | `+0.0002` (`+2/-1`) | `+0.0000` | `+0.0002` | `-0.0006` | `+0.0000` |
| `A8c` Networking + UNIQ (`penalty=0.5`) | `+0.0017` (`+11/-8`) | `+0.0017` | `+0.0006` | `+0.0020` | `+0.0004` |

**UNIQ diagnosis:** Under `wave_d_s4_t1a` in isolated batches, `enveda_natural_products` (171) and `timsbench_plant_standards` (17) have **0** Place-1 collisions; `public_natural_products` (23 isolated source libraries, 866 mols) has only **9** collision groups (6 one-right, 3 neither-right); `gnps_timstof_stress` (6 isolated 400-mol batches, 2,336 mols) has **23** groups (12 one-right, 11 neither-right). UNIQ is flat alone and slightly hurts when combined with networking, so it stays OFF (`enable_uniq=False`).

## 4. Batch-Size Sensitivity & Projected Kaggle Runtime

- **Batch-size sensitivity (`RECOMMENDED_CONFIG`, `noref` MRR@25 diff, 3 seeds):**
  - `enveda_natural_products`: `n=50` `+0.0001`, `n=100` `+0.0009`, `n=171` `+0.0022` (monotonically increasing with batch size).
  - `public_natural_products` (random mixed-library partitions): `n=50` `+0.0005`, `n=100` `+0.0008`, `n=171` `+0.0006`, `n=400` `+0.0007` (vs `+0.0030` inside its 23 isolated `source_studies` laboratory batches, confirming that true within-laboratory chemical series drive the gain).
- **Projected Kaggle runtime on 400 molecules (`RECOMMENDED_CONFIG`):** **`1.65 seconds`** cold single-threaded (RDKit caches cleared; 174 anchors, 128 updated queries, 42 biosynthetic-delta edges). Zero external model files or GPU required.

## 5. Locked External CASMI Check (Single Run, Zero Tuning)

Authorized by coordinator (`#20`) after fresh read-only independent reviewer `VERDICT: PASS` (`rev-t1c-delta`, `#13` & `#19`, recorded in [`reviewer_pass_record.md`](reviewer_pass_record.md)). Run via [`run_casmi_external.py`](run_casmi_external.py) using locked `RECOMMENDED_CONFIG` on live `wave_d_s4_t1a` ranked outputs (each CASMI dataset strictly as one isolated batch; `casmi2022_transfer` Track 1C runtime `2.04s`, `casmi2017` `0.37s`) and judged by official `judge.py dirs --casmi-locked` ([`judge_casmi_external.json`](judge_casmi_external.json)):

| Dataset & Stratum | N | `noref` Diff [95% CI] (`+/-`, T1) | `twins` Diff [95% CI] (`+/-`, T1) | `nolib` Diff [95% CI] (`+/-`, T1) |
|---|---:|---|---|---|
| `casmi2022_transfer` `all` | 467 | `+0.0014` `[-0.0006, +0.0046]` (`+9/-6`, 188→189) | `+0.0016` `[-0.0001, +0.0047]` (`+9/-5`, 198→199) | `+0.0014` `[-0.0006, +0.0046]` (`+9/-6`, 196→197) |
| `casmi2022_transfer` `unseen_noref` | 372 | **`+0.0022`** `[+0.0001, +0.0061]` (`+9/-3`, 124→125) | **`+0.0022`** `[+0.0001, +0.0061]` (`+9/-3`, 124→125) | **`+0.0022`** `[+0.0001, +0.0061]` (`+9/-3`, 127→128) |
| `casmi2022_transfer` `key171` (`unseen_noref_annotated`) | 171 | **`+0.0041`** `[+0.0000, +0.0122]` (`+4/-0`, 72→73) | **`+0.0041`** `[+0.0000, +0.0122]` (`+4/-0`, 72→73) | **`+0.0041`** `[+0.0000, +0.0122]` (`+4/-0`, 75→76) |
| `casmi2022_transfer` `pubchem_201` (`unseen_noref_pubchem_only`) | 201 | `+0.0006` `[-0.0001, +0.0016]` (`+5/-3`, 52→52) | `+0.0006` `[-0.0001, +0.0016]` (`+5/-3`, 52→52) | `+0.0006` `[-0.0001, +0.0016]` (`+5/-3`, 52→52) |
| `casmi2017` `all` | 164 | `-0.0047` `[-0.0124, +0.0000]` (`+1/-4`, 96→95) | `-0.0017` `[-0.0050, +0.0000]` (`+1/-3`, 106→106) | `-0.0078` `[-0.0183, -0.0001]` (`+1/-5`, 102→100) |
| `casmi2017` `unseen_noref` | 20 | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`, 8→8) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`, 8→8) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`, 8→8) |

## 6. Proposed Integrator Wiring (After Pre-Merge Review & Locked CASMI Check)

Not edited on this branch (per workstream ownership). If promoted after independent review and locked CASMI check:
1. Declare opt-in `batch_delta_net_weight=0.0` (and optional `batch_delta_net_sim_mode="modcos"`, `batch_delta_net_query_max_p1=0.90`) in `pipeline/config.py`, keeping default `0.0` bit-for-bit unchanged.
2. Call `batch_delta_net.apply_batch_delta_network` as an opt-in second pass in `pipeline/isomer_rank/stage.py` when `batch_delta_net_weight > 0`.
