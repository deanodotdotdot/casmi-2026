# W13-C1 Probe 3: Class 2B, Weight Curves Beyond 1.5%, Conditional Weighting, & H1 Pre-Shortlist Retrieval

## Executive Summary (GO / NO-GO)

| Probe Question | Verdict | Headline Result (0 CU, 0 CASMI Reads, 0 `final_slice_t1` Overlap) |
|---|---|---|
| **Uniform `w = 0.15 / 0.20` leaderboard probe** | **NO-GO** | Unlocks `boardsim_ac` `C2B +0.0064..+0.0083` (`ov +0.0014..+0.0017`), but **violates the `enveda_0_4 / timsbench` guardrail**: `h75_25` drops `enveda_0_4 -0.0088/-0.0089` (`3` Top-1 flips `1->2`) and `timsbench -0.0392` (`2` flips: `1->2` and `2->3`). |
| **Part 3A: Conditional / unannotated-focused `W13-C1` weighting (`0%` prior shrinkage, `w >= 0`)** | **GO** | **Strict 5-fold nested OOF (`strict=True` all 3 modes):** `enveda_0_4 +0.0002`, `timsbench +0.0000`, `dev_pubchem_only +0.0141 [+0.0070, +0.0217]`, `dev_0_4 +0.0023 [+0.0003, +0.0043]`. Consensus pure molecule-level rule **`mol_top1pub_h75_25_w250`** (`w=0.25` when `top1` is PubChem-only, else `0.015`, zero candidate-class differential) reaches `boardsim_ac` **`ov +0.00132 [-0.00011, +0.00264]`**, **`C2B +0.00540 [-0.00152, +0.01152]`**, **`C2A +0.00055`**, **`C1 +0.00037`**. Candidate-level **`cand_pub_h50_50_b015_p050`** reaches CI-positive **`ov +0.00254 [+0.00148, +0.00374]`**, **`C2B +0.01260 [+0.00742, +0.01897]`** (with strict `enveda/timsbench +0.0000`, caveat below). |
| **Part 3B: `W13-C1 H1` (`5,286`-bit FP) in pre-shortlist retrieval (`Class 2B` `Hit@100`)** | **NO-GO** | On `335` real `index.arrow` molecules (`821,446` candidates, `37` masked `Class 2B` misses outside `K=100`), `ens4` alone hits **`0.8895` (`298/335`)**. Blending `ens4 + alpha * H1-BCE` peaks at net **`+1`** rescue (`0.8925`, `+0.0030 [-0.0119, +0.0179]` at `alpha=0.50`) while losing `-0.0119` on `enveda_0_4` (`-2` mols); `H1-Tanimoto` is flat/negative everywhere (`0.0000` to `-0.0239`). |

All numbers below are verified directly against raw [`probe3_results.json`](probe3_results.json) (`casmi_files_read = 0`, `final_slice_t1_overlap = 0`, exact per-molecule variance lock `max_abs_std_ratio_err = 0.0`).

---

## Part 3A: Complete `W13-C1` Weight Curves (`dev04_cube` & `boardsim_ac`)

Evaluated merged `build/w13c1_subformula_v2/w13c1_v2_dev04_scores.parquet` across `w = 0.015, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30` and 4 head mixes (`h75_25`, `h50_50`, `pure_h2`, `pure_h1_bce`) with exact per-molecule `stdR == 1.0000` variance lock (`0%` prior shrinkage, `w >= 0`).

### 1. `dev04_cube` (`noref` paired deltas vs `wave_d_s4_t1a_v2_t1c`, `w = 0.000`)

| Variant | `w` | Strict (`env/tb>=0` 3 modes) | `enveda_0_4` | `timsbench` | `np_0_4` | `np_cho` | `gnps_0_4` | `dev_0_4` | `dev_pubchem_only` |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `h75_25` | `0.015` | **PASS** | `+0.0000` | `+0.0000` | `+0.0001` | `+0.0001` | `+0.0009` | `+0.0007` | `+0.0023` |
| `h75_25` | `0.030` | FAIL | `+0.0000` | `-0.0098` | `-0.0005` | `-0.0005` | `+0.0015` | `+0.0009` | `+0.0044` |
| `h75_25` | `0.050` | FAIL | `-0.0059` | `-0.0392` | `-0.0018` | `-0.0009` | `+0.0024` | `+0.0011` | `+0.0072` |
| `h75_25` | `0.100` | FAIL | `-0.0060` | `-0.0392` | `-0.0039` | `-0.0041` | `+0.0043` | `+0.0018` | `+0.0154` |
| `h75_25` | `0.150` | FAIL | `-0.0088` | `-0.0392` | `-0.0052` | `-0.0060` | `+0.0053` | `+0.0021` | `+0.0169` |
| `h75_25` | `0.200` | FAIL | `-0.0089` | `-0.0392` | `-0.0053` | `-0.0056` | `+0.0050` | `+0.0019` | `+0.0169` |
| `h75_25` | `0.250` | FAIL | `-0.0088` | `-0.0686` | `-0.0058` | `-0.0062` | `+0.0055` | `+0.0020` | `+0.0178` |
| `h75_25` | `0.300` | FAIL | `-0.0090` | `-0.0686` | `-0.0064` | `-0.0071` | `+0.0042` | `+0.0010` | `+0.0165` |
| `h50_50` | `0.015` | **PASS** | `+0.0000` | `+0.0000` | `-0.0000` | `+0.0002` | `+0.0004` | `+0.0003` | `+0.0021` |
| `h50_50` | `0.150` | FAIL | `-0.0123` | `-0.0294` | `-0.0050` | `-0.0043` | `+0.0053` | `+0.0021` | `+0.0142` |
| `h50_50` | `0.200` | FAIL | `-0.0123` | `-0.0294` | `-0.0058` | `-0.0059` | `+0.0052` | `+0.0019` | `+0.0154` |
| `pure_h2` | `0.050` | FAIL | `+0.0003` | `-0.0098` | `-0.0003` | `-0.0004` | `+0.0027` | `+0.0018` | `+0.0100` |
| `pure_h2` | `0.150` | FAIL | `-0.0028` | `-0.0098` | `-0.0019` | `-0.0035` | `+0.0051` | `+0.0029` | `+0.0178` |
| `pure_h2` | `0.200` | FAIL | `-0.0054` | `-0.0392` | `-0.0036` | `-0.0061` | `+0.0044` | `+0.0020` | `+0.0189` |
| `pure_h1_bce` | `0.015` | FAIL | `-0.0094` | `-0.0294` | `-0.0019` | `-0.0005` | `+0.0004` | `-0.0003` | `+0.0013` |
| `pure_h1_bce` | `0.150` | FAIL | `-0.0198` | `-0.0294` | `-0.0088` | `-0.0079` | `+0.0036` | `-0.0002` | `+0.0059` |

**Key takeaway:** Uniform higher `W13-C1` weight creates a sharp regime split on `dev04_cube`: `dev_pubchem_only` surges (`+0.0169..+0.0189`) and `gnps_0_4` rises (`+0.0053`), while annotated `enveda_0_4`, `timsbench`, and `np_0_4` fall monotonically across `w = 0.05..0.25`.

### 2. `boardsim_ac` (`20 x 400` on `reach_v4_shift_p59_fb`, baseline `mean_mrr = 0.43129`)

| Variant | `w` | Overall Delta [95% CI] | `C1` | `C2A` | `C2B` Delta [95% CI] | `C3A` | `C3B` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h75_25` | `0.015` | `+0.0003 [-0.0000, +0.0005]` | `+0.0001` | `+0.0001` | `+0.0011 [-0.0001, +0.0025]` | `-0.0001` | `+0.0000` |
| `h75_25` | `0.100` | `-0.0001 [-0.0015, +0.0011]` | `+0.0009` | `-0.0035` | `+0.0026 [-0.0031, +0.0072]` | `-0.0001` | `-0.0001` |
| `h75_25` | `0.150` | `+0.0014 [-0.0018, +0.0046]` | `+0.0019` | `-0.0012` | `+0.0064 [-0.0002, +0.0124]` | `-0.0001` | `-0.0000` |
| `h75_25` | `0.200` | `+0.0017 [-0.0018, +0.0051]` | `+0.0019` | `-0.0013` | **`+0.0083 [+0.0011, +0.0146]`** | `-0.0002` | `-0.0001` |
| `h75_25` | `0.250` | `+0.0017 [-0.0020, +0.0052]` | `+0.0019` | `-0.0023` | **`+0.0087 [+0.0011, +0.0156]`** | `+0.0002` | `-0.0001` |
| `h50_50` | `0.150` | `+0.0024 [-0.0001, +0.0052]` | `+0.0017` | `+0.0013` | **`+0.0086 [+0.0021, +0.0149]`** | `+0.0002` | `-0.0001` |
| `h50_50` | `0.200` | `+0.0023 [-0.0003, +0.0052]` | `+0.0019` | `+0.0009` | **`+0.0083 [+0.0015, +0.0147]`** | `+0.0002` | `-0.0001` |
| `h50_50` | `0.250` | `+0.0027 [-0.0007, +0.0062]` | `+0.0020` | `+0.0018` | **`+0.0093 [+0.0019, +0.0163]`** | `+0.0002` | `+0.0002` |
| `pure_h2` | `0.200` | `+0.0006 [-0.0033, +0.0045]` | `+0.0017` | `-0.0016` | `+0.0035 [-0.0050, +0.0112]` | `-0.0002` | `-0.0000` |
| `pure_h1_bce` | `0.100` | **`+0.0023 [+0.0002, +0.0050]`** | `+0.0013` | `+0.0024` | **`+0.0069 [+0.0024, +0.0116]`** | `+0.0003` | `+0.0001` |
| `pure_h1_bce` | `0.200` | **`+0.0032 [+0.0008, +0.0058]`** | `+0.0000` | `+0.0039` | **`+0.0107 [+0.0034, +0.0182]`** | `+0.0005` | `+0.0004` |

**Why a uniform `w = 0.15 / 0.20` leaderboard probe is NO-GO:** The `boardsim_ac` pool is 89% `gnps_timstof` and 11% `enveda + timsbench`. Uniform `w = 0.15/0.20` gains on GNPS-dominated `Class 2B`, but directly violates our `AGENTS.md` rule by dropping `enveda_0_4` (`-0.0088/-0.0089` for `h75_25`, `-0.0123` for `h50_50`) and `timsbench` (`-0.0392` / `-0.0294`) on `dev04_cube`. Conditional weighting (below) captures the `Class 2B` gain **without** paying that `enveda_0_4 / timsbench` tax.

---

## Forensic Audit: `ev-70f7877841ae4d90` and `enveda_0_4 / timsbench` Rank Movers

### 1. Why `ev-70f7877841ae4d90` (`timsbench`, `C11H6O3`, `ZCCUUQDIBDJBTK`) flips `2 -> 3`
- **Metadata & subformula coverage:** Single spectrum with **missing adduct (`adduct = "nan"`)** and **missing collision energy (`-1.0 eV`)** at `precursor_mz = 187.0393` (`26` peaks). Because the adduct string is `nan`, `tokenize_spectrum` assigns **`0 / 26` peaks (`0.0%` subformula coverage)**.
- **Razor-thin base margin:** Rank 2 (`ZCCUUQDIBDJBTK`, answer, `tot_base = 31.5519`, `sp = 33.0197`, `prior = -1.4677`) leads Rank 3 (`XDROKJSWHURZGO`, `tot_base = 31.5423`, `sp = 32.9070`, `prior = -1.3647`) by only **`+0.00962`** (out of `std_sp_base = 4.1081`).
- **`H2` vs `H1` split:** With `0%` subformula coverage, `H2` favors Rank 3 (`z_h2 = +0.7417` vs `+1.0158`, diff **`-0.2740`**), while `H1-BCE` strongly favors the true answer (`z_h1 = +0.5796` vs `+0.2155`, diff **`+0.3642`**).
- Consequently, `h75_25` (`z_blend diff = -0.1145`) flips `2 -> 3` at `w = 0.020`, whereas `h50_50` (`+0.0451`) and `pure_h1_bce` (`+0.3642`) keep Rank 2 across the entire `w = 0.000..0.300` curve.

### 2. Every `enveda_0_4` / `timsbench` mover at `w = 0.05..0.20` (`h75_25`, `noref`)
`enveda_0_4` **falls monotonically** (`-0.0059` at `0.05` -> `-0.0089` at `0.20`). Every regression is an **annotated (`pubchem_only = False`)** molecule:
- `enveda_0_4` (`3` Top-1 losses `1->2`): `ev-14e8c0b6e21a74f7` (`266.13 Da`, `w>=0.05`), `ev-2380823eb4c738cc` (`477.26 Da`, `w>=0.05`), `ev-2480a2ab99df37a4` (`416.33 Da`, `w>=0.15`), plus `ev-083fcd23cc8c93a5` (`23->24`, `-0.0018`). Only 1 tail molecule improves (`ev-680e20d354e0c5c1`, `24->18`, `+0.0139`).
- `timsbench` (`2` losses): `ev-054ce0e8ddfa13d8` (`1->2`, `-0.5000`, `w>=0.05`) and `ev-70f7877841ae4d90` (`2->3`, `-0.1667`, `w>=0.02`).

---

## Conditional / Unannotated-Focused `W13-C1` Weighting (Strict 5-Fold Nested OOF)

Tested `74` label-free conditional rules (`0%` prior shrinkage, `w >= 0`, exact `stdR == 1.0000`) across 6 gating families. `19/74` configs pass strict `enveda_0_4 >= 0` AND `timsbench >= 0` across all 3 modes (`noref`, `twins`, `nolib`).

### 1. Strict 5-Fold Nested OOF (`dev04_cube`)
- **Fold selections (maximizing training-fold `dev_pubchem_only` subject to strict `enveda/timsbench >= 0` across all 3 modes):** Folds `0, 2, 3, 4` -> `mol_top1pub_h75_25_w250`; Fold `1` -> `mol_top1pub_pure_h2_w250`.
- **Nested OOF `dev04_cube` (`strict_env_tb_ge_0 = True` across all 3 modes):**
  - `noref`: `enveda_0_4 +0.0002 [+0.0000, +0.0007]`, `timsbench +0.0000`, `np_0_4 -0.0015 [-0.0044, +0.0011]`, `gnps_0_4 +0.0039 [+0.0013, +0.0065]`, `dev_0_4 +0.0023 [+0.0003, +0.0043]`, **`dev_pubchem_only +0.0141 [+0.0070, +0.0217]`**.
  - `twins`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, `gnps_0_4 +0.0024 [+0.0001, +0.0048]`, `dev_0_4 +0.0010`, **`dev_pubchem_only +0.0092 [+0.0032, +0.0157]`**.
  - `nolib`: `enveda_0_4 +0.0002`, `timsbench +0.0000`, `gnps_0_4 +0.0042 [+0.0012, +0.0073]`, `dev_0_4 +0.0024 [+0.0001, +0.0047]`, **`dev_pubchem_only +0.0149 [+0.0073, +0.0230]`**.

### 2. Top Strict-PASS Conditional Rules on `boardsim_ac` (`20 x 400`, baseline `0.43129`)

| Rule (all strict `env/tb >= 0` across 3 modes) | Type | `dev_pub` (`noref`) | `boardsim_ac` Overall [95% CI] | `C1` | `C2A` | `C2B` Delta [95% CI] | `C3A` | `C3B` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`mol_top1pub_h75_25_w250`** *(4/5-fold OOF consensus)* | Pure mol-level (`w=0.25` if `top1` PubChem-only, else `0.015`) | `+0.0158` | **`+0.00132 [-0.00011, +0.00264]`** | `+0.00037` | `+0.00055` | **`+0.00540 [-0.00152, +0.01152]`** | `+0.00014` | `+0.00012` |
| `mol_top1pub_pure_h2_w250` | Pure mol-level (`pure_h2`, `w=0.25` / `0.0`) | `+0.0146` | `+0.00127 [-0.00069, +0.00329]` | `+0.00059` | `+0.00340` | `+0.00212 [-0.00693, +0.00931]` | `-0.00026` | `+0.00026` |
| **`cand_pub_h50_50_b015_p050`** *(see caveat)* | Cand-level (`w_ann=0.015`, `w_pub=0.050`, `h50_50`) | `+0.0030` | **`+0.00254 [+0.00148, +0.00374]`** | `+0.00011` | `+0.00009` | **`+0.01260 [+0.00742, +0.01897]`** | `-0.00012` | `+0.00002` |
| `cand_pub_dis_pure_h2_w100` *(see caveat)* | Cand-level (`w_pub=0.10` if `disagree`, else `0.0`) | `+0.0003` | `+0.00582 [+0.00368, +0.00851]` | `+0.00003` | `-0.00082` | `+0.02988 [+0.01945, +0.04141]` | `+0.00002` | `+0.00008` |

**Audit caveat on candidate-level differential weighting (`w_pub > w_ann`):** Shortlisted candidates have `mean(z_h2) = +0.0795` (PubChem-only) and `+0.3468` (annotated), while true answers have `mean(z_h2) = +1.3339` (`mean(z_50) = +1.0206`). Giving `w_pub > w_ann` selectively amplifies high-`W13-C1` PubChem-only candidates relative to annotated decoys—acting as a `W13-C1`-gated prior-gap reducer on `Class 2B` (driving `C2B +0.0126..+0.0299` while nudging `dev04_cube np_0_4` by `-0.0010..-0.0018`). By contrast, **`mol_top1pub_h75_25_w250`** uses a single scalar weight per molecule (zero candidate-class differential, zero implicit prior shift) and is positive on **every single `boardsim_ac` stratum** (`C1 +0.00037`, `C2A +0.00055`, `C2B +0.00540`, `C3A +0.00014`, `C3B +0.00012`).

---

## Part 3B: `W13-C1 H1` (`5,286`-Bit FP) in Pre-Shortlist Retrieval (`Class 2B` Masked `Hit@100`)

Evaluated `335` unseen `timsTOF` NP molecules (`168` `enveda_0_4`, `17` `timsbench`, `150` stratified `in_coconut` `timstof_np_expanded`; `335/335` `answer_in_index`, `286` non-trivial `>100`-cand pools totaling `821,446` real `index.arrow` rows and `736,048` unique SMILES) using exact full-formula `Class 2B` masked pre-shortlist (`boardsim_ac_data.exact_full_formula_masked_prior`).

- **Baseline (`ens4` alone, `K = 100`):**
  - `all (335)`: `Hit@100 = 0.88955` (`298/335`, **`37` misses** outside `K = 100`).
  - `enveda_0_4 (168)`: `0.98810` (`2` misses); `timsbench (17)`: `0.41176` (`10` misses); `timstof_np_150 (150)`: `0.83333` (`25` misses).
- **Standalone `H1` ablations:** `pure_h1_bce` `Hit@100 = 0.65075` (`-0.23881`, `+5/-85`), `pure_h1_tani` `0.68657` (`-0.20299`, `+6/-74`).
- **`ens4 + alpha * W13-C1 H1` (per-molecule std-matched, `0%` prior shrinkage):**

| Scorer | `alpha` | `C2B all` `Hit@100` | Delta [95% CI] | Rescued / Dropped (Net) | `enveda_0_4` | `timsbench` | `timstof_np_150` | `C2A all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `h1_bce` | `0.05` | `0.8895` | `+0.0000 [-0.0090, +0.0090]` | `+1 / -1 (0)` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0060` |
| `h1_bce` | `0.10` | `0.8866` | `-0.0030 [-0.0149, +0.0060]` | `+1 / -2 (-1)` | `-0.0060` | `+0.0000` | `+0.0000` | `+0.0060` |
| `h1_bce` | `0.20` | `0.8836` | `-0.0060 [-0.0179, +0.0060]` | `+1 / -3 (-2)` | `-0.0119` | `+0.0000` | `+0.0000` | `+0.0060` |
| `h1_bce` | `0.50` | `0.8925` | `+0.0030 [-0.0119, +0.0179]` | `+4 / -3 (+1)` | `-0.0119` | `+0.0000` | `+0.0200` | `+0.0030` |
| `h1_bce` | `1.00` | `0.8776` | `-0.0119 [-0.0358, +0.0090]` | `+5 / -9 (-4)` | `-0.0298` | `+0.0000` | `+0.0067` | `+0.0119` |
| `h1_tani` | `0.10` | `0.8866` | `-0.0030 [-0.0090, +0.0000]` | `+0 / -1 (-1)` | `-0.0060` | `+0.0000` | `+0.0000` | `+0.0060` |
| `h1_tani` | `0.50` | `0.8776` | `-0.0119 [-0.0269, +0.0000]` | `+1 / -5 (-4)` | `-0.0119` | `+0.0000` | `-0.0133` | `+0.0030` |
| `h1_tani` | `1.00` | `0.8657` | `-0.0239 [-0.0478, +0.0000]` | `+4 / -12 (-8)` | `-0.0238` | `+0.0000` | `-0.0267` | `+0.0060` |

- **Projected `Class 2B` MRR lift & Kaggle `400`-mol runtime cost:**
  - At the best point (`h1_bce alpha=0.50`, net `+1/335` = `+0.0030` `Hit@100`), the projected `Class 2B` MRR lift is `< +0.001` overall and **negative** on `enveda_0_4` (`-0.0119` `Hit@100`).
  - Measured runtime (`0` Graphormer passes): `W13-C1` spectrum encoding `86.6 ms/mol` CPU (`~34.6 s` CPU / `~1.4 s` GPU for 400 mols), bit-packed `fp5286` `10,292 SMILES/s` on 6 workers (`~128.1 s` on Kaggle 4 vCPUs for `~879k` unique full-formula SMILES), GEMV `H1` scoring `14.4 ms/mol` (`~5.8 s` for 400 mols) -> **~135–169 s extra Kaggle runtime for zero/negative `Class 2B` rescue**. Clear **NO-GO**.
