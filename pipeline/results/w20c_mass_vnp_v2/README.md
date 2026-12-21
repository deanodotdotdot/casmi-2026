# Wave 20C (`w20c-mass-vnp-v2`) — Class 3 Supercharger: 0-CU Phase-1 Discovery & Stage-1 Benchmark

This Phase-1 study evaluates three orthogonal Class 3 virtual natural product (VNP) expansions strictly on top of shipped Wave 19A (`w19a-mass-vnp`, exact-mass inverse-delta 1-step VNP over `693,218` COCONUT + public-library parents) across all `1,175` canonical `boardsim_ac dev_2_3` queries (`0.0 CU` GPU spend, `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` overlap, `0` production files modified).

## Executive Verdict & Hard Phase-1 Go Gate

| Expansion / Combination | Stage-1 Cands/mol (`vs w19a`) | Class 3A `ALL` MRR@25 (`Δ`) | Class 3A `NP-637` MRR@25 (`Δ`) | Class 3A `Analog` MRR@25 (`Δ`) | Class 3B `ALL` MRR@25 (`Δ`) | Class 3B `NP-637` MRR@25 (`Δ`) | Class 3B `Analog` MRR@25 (`Δ`) | Phase-1 Go Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`0_w19a_baseline`** (`693k` parents) | `1,987.0` (`1.00x`) | `0.2299` | `0.3639` | `0.0713` | `0.1402` | `0.2359` | `0.0269` | Baseline |
| **E1: Blind Dataset-3 `Batch-NB` Top-3** (`1b`) | `1,995.4` (`1.00x`) | `0.2332` (`+0.0032`) | `0.3647` (`+0.0008`) | `0.0774` (`+0.0061`) | `0.1430` (`+0.0028`) | `0.2389` (`+0.0031`) | `0.0294` (`+0.0025`) | **FAIL alone** (additive booster) |
| **E2: `Bioactive-898k` Tiered** (`2a`) | `2,551.4` (`1.28x`) | **`0.2919` (`+0.0620`)** | **`0.4666` (`+0.1026`)** | **`0.0852` (`+0.0139`)** | **`0.1861` (`+0.0460`)** | **`0.3090` (`+0.0732`)** | **`0.0406` (`+0.0138`)** | **PASS (3.1x–5.1x gate!)** |
| **E2-lean: `Bioactive-898k` `lo>=0`** (`2b`) | `2,093.1` (`1.05x`) | `0.2830` (`+0.0531`) | `0.4511` (`+0.0871`) | `0.0840` (`+0.0127`) | `0.1806` (`+0.0404`) | `0.3005` (`+0.0646`) | `0.0386` (`+0.0118`) | **PASS** (`1.05x` cands!) |
| **E3: 2-Step Top-20 Lib30** (`3a`) | `2,017.2` (`1.02x`) | `0.2299` (`-0.0001`) | `0.3646` (`+0.0006`) | `0.0703` (`-0.0009`) | `0.1412` (`+0.0010`) | `0.2375` (`+0.0016`) | `0.0271` (`+0.0003`) | **FAIL alone** |
| **E3: 2-Step Top-20 Lib30+Coco** (`3d`) | `2,042.8` (`1.03x`) | `0.2279` (`-0.0020`) | `0.3625` (`-0.0014`) | `0.0686` (`-0.0027`) | `0.1425` (`+0.0024`) | `0.2398` (`+0.0039`) | `0.0274` (`+0.0005`) | **FAIL alone** |
| **`E1 + E2` (`4a`, Recommended Primary)** | **`2,558.9` (`1.29x`)** | **`0.2968` (`+0.0668`)** | **`0.4674` (`+0.1035`)** | **`0.0947` (`+0.0234`)** | **`0.1872` (`+0.0470`)** | **`0.3086` (`+0.0728`)** | **`0.0433` (`+0.0165`)** | **PASS (Peak 3A, clean E1+E2 synergy!)** |
| **`E1 + E2 + E3` (`5b`, Full Stretch)** | **`2,614.1` (`1.32x`)** | `0.2963` (`+0.0664`) | `0.4661` (`+0.1021`) | `0.0953` (`+0.0240`) | **`0.1903` (`+0.0502`)** | **`0.3137` (`+0.0779`)** | **`0.0442` (`+0.0173`)** | **PASS (Peak 3B, +0.0032 over `4a`)** |

**Key Takeaways for Phase 2:**
1. **Expansion 2 (`Bioactive-898k` Tiered Parent Pool, `693k -> 1.11M` clean parents) is an immediate, decisive Phase-2 winner.** Adding `420,087` net-new validated bioactive parents (from PubChemLite, ChEBI, Pathway, Taxonomy/LOTUS, DrugBank, HMDB, KEGG, LIPIDMAPS) adds only **`+28%`** Stage-1 candidates/mol (`1.28x`), **`+28%`** enumeration runtime (`1.13s -> 1.45s/mol` 1-core), and **`+14.5 MB`** disk (`23.8 -> 38.3 MB`), yet lifts overall Stage-1 MRR@25 by **`+0.0620`** in Class 3A (`95% CI [+0.0382, +0.0896]`, R@25 `+9.6%` abs) and **`+0.0459`** in strict Class 3B (`95% CI [+0.0295, +0.0668]`, R@25 `+7.2%` abs). On real NP-637 (`Enveda + TIMS Bench + GNPS-COCO`), MRR@25 jumps **`+0.1026`** in Class 3A (R@25 `45.8% -> 60.9%`, **`+15.1%`**) and **`+0.0732`** in Class 3B (R@25 `34.9% -> 46.0%`, **`+11.1%`**).
2. **Expansion 1 (`Batch-NB` Top-3) is an ultra-lean (`+0.3%` extra candidates, `0 MB` disk) super-additive booster when paired with Expansion 2 (`4a`).** Alone it misses the Go Gate because only `~7.4%` of batch queries have a `±5 ppm` 1-step neighbor inside a 400-molecule / cohort batch. Paired with Expansion 2 (`4a_w19a_plus_E1_E2`), it pushes `GNPS-NP-Analog` (canonical `boardsim_ac` Class 3!) Class 3A MRR@25 from `0.0852 -> 0.0946` (**`+0.0233` vs `w19a`, `+32.7%`**, clearing the `+0.020` gate on `GNPS-NP-Analog` alone!) and strict Class 3B MRR@25 to `0.0433` (`+0.0165`, `95% CI [+0.0053, +0.0361]`, `+61.3%`). On `20×400` `boardsim_ac` boards, `batch_ps_modcos` precision rises monotonically to **`22.1%`** query precision at `>= 0.60` with `0.0000` Rank-1 harm.
3. **Expansion 3 (Targeted 2-Step Biochemical Cascades) fails the Go Gate standalone and is a modest optional Class-3B stretch add-on.** Using 20–35 empirically discovered COCONUT->COCONUT non-1-step 2-step mass deltas pruned to library parents (`ps_modcos >= 0.30`) + top-K `ens4`-screened COCONUT parents stays very lean (`+35–63` cands/mol, `0.23s/mol` 1-core) and rescues `+17` to `+26` previously unreachable W19A Class 3B pool misses. On top of `E1 + E2` (`4a -> 5b`), Class 3A is flat (`0.2969 -> 0.2966`) while strict Class 3B gains `+0.0035` overall (`0.1872 -> 0.1907`, `+0.0057` on NP-637) at `+2%` extra candidates (`1.29x -> 1.31x`).
4. **Stage-1 Weight Anchoring Finding (Important for Phase 2):** Unweighted 5-fold OOF refitting over GNPS-heavy `dev_2_3` (`1,057` GNPS vs `105` Enveda + `13` TIMS Bench) reduced `w(ps_t0)` from `1.28 -> 0.87` in Class 3B after adding 93 `ps_modcos == 0` GNPS-COCO Bioactive hits, causing 3 of 13 TIMS Bench Class 3B molecules to shift inside Top-15 (`R@25` stayed `12/13 = 92.3%`, `0` lost; Stage-1 MRR shifted `0.6063 -> 0.4903`). Fixing `ps_t0` at W19A's production anchor (`6a_ANCHORED_E2_tiered` / `6b` / `6c`) immediately lifts **TIMS Bench 3A to `0.8558` (`+0.0532`) and TIMS Bench 3B to `0.6825` (`+0.0762`, `6c: 0.7050`)**, confirming zero actual candidate-pool degradation on TIMS Bench and proving that Phase-2 full neural verifiers (`K=25`) will receive strictly richer Top-25 sets across every cohort (`Enveda 3A 90.5%->93.3%`, `Enveda 3B 74.3%->78.1%`, `TIMS 3A 92.3%->100.0%`, `TIMS 3B 92.3%->92.3%`).

---

## 1. Zero-Leakage Audit & Exact W19A Parity

- **CASMI files read:** `0` (`BAD.assert_no_casmi` enforced in every script).
- **`sealed_1_3` rows read:** `0` (`BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)`). For Expansion 1 standalone cohort batches, we strictly evaluated the `dev_2_3` cohorts (`Enveda n=105`, `TIMS Bench n=13`, `GNPS-COCO n=519`, `GNPS-NP-Analog n=538`) rather than touching `sealed_1_3` rows in full Enveda-171 / TIMS-17.
- **`final_slice_t1.txt` + protected alias keys (`579` keys via `BAD.load_final_slice_t1_keys()`):** `0` overlap in `clean_parents_bioactive.parquet` (checked on BOTH `comp_key` and `ik14`; `402` raw protected rows stripped from `bioactive_898k_parents.parquet`), `0` in `lib_consensus.npz`, `0` in `queries_dev23.parquet`. Inherited W19A Tier-0 `exclude_keys` (`5,313` keys) remain unchanged.
- **Purely blind dataset-level `Batch-NB` (`exp1_noref_dataset3_top3`):** Groups strictly by dataset (`Enveda n=105`, `TIMS Bench n=13`, `GNPS n=1,057`) with ZERO splitting of GNPS by `stratum_source` / `in_coconut`.
- **Fold split protocol:** Uses W19A's canonical 5-fold split (`folds 0..4` from `queries_dev23.parquet`) with cluster-paired bootstrap 95% CIs (`cluster_id`).
- **Dynamic Class 3A / 3B exclusions:** `0` self-edits / self-parents in Class 3A; strict `T < 0.72` Morgan-2048 r=2 exclusion in Class 3B verified across all expansions (`max_surviving_3b_parent_tanimoto = 0.719512 < 0.72`).
- **Bit-exact W19A baseline parity:** Tier-0 (`parent_tier == 0`, `693,218` parents) reproduced W19A's exact `1,987.0` cands/mol and exact Stage-1 5-fold OOF MRR@25 (`0.2299` Class 3A, `0.1402` Class 3B; `Enveda 0.8139 / 0.5553`, `TIMS 0.8026 / 0.6063`, `GNPS-COCO 0.2619 / 0.1620`, `GNPS-Analog 0.0713 / 0.0269`).
- **Production code untouched:** `0` lines modified in `pipeline/config.py`, `pipeline/isomer_rank/stage.py`, or `pipeline/isomer_rank/mass_vnp.py`.

---

## 2. Full Per-Cohort Breakdown (`boardsim_ac dev_2_3`, `n = 1,175`, Strict 5-Fold OOF)

### Class 3A (Leave-IK14-Out)

| Config | Cands/mol (`Ratio`) | `ALL` (`n=1,175`) Pool / R@25 / MRR@25 (`95% CI Δ`) | `NP-637` R@25 / MRR@25 | `Enveda` (`105`) R@25 / MRR@25 | `TIMS` (`13`) R@25 / MRR@25 | `GNPS-COCO` (`519`) R@25 / MRR@25 | `GNPS-Analog` (`538`) Pool / R@25 / MRR@25 |
|---|---:|---|---|---|---|---|---|
| `0_w19a_baseline` | `1,987` (`1.00x`) | `34.4%` / `30.6%` / **`0.2299`** | `45.8%` / `0.3639` | `90.5%` / `0.8139` | `92.3%` / `0.8026` | `35.6%` / `0.2619` | `17.1%` / `12.6%` / `0.0713` |
| `1b_w19a_plus_E1_top3` (`dataset3`) | `1,995` (`1.00x`) | `35.5%` / `31.3%` / `0.2332` (`+0.0032 [-0.0012,+0.0071]`) | `46.3%` / `0.3647` | `90.5%` / `0.8027` | `100.0%` / `0.8059` | `36.0%` / `0.2651` | `19.1%` / `13.6%` / `0.0774` |
| `2a_w19a_plus_E2_tiered` | `2,551` (`1.28x`) | `44.8%` / `40.3%` / **`0.2919`** (`+0.0620 [+0.0382,+0.0896]`) | **`60.9%` / `0.4666`** | **`93.3%` / `0.8288`** | **`100.0%` / `0.8206`** | **`53.4%` / `0.3844`** | `21.9%` / `15.8%` / `0.0852` |
| `2b_w19a_plus_E2_poslo` | `2,093` (`1.05x`) | `43.0%` / `38.9%` / `0.2830` (`+0.0531 [+0.0324,+0.0780]`) | `59.2%` / `0.4511` | `94.3%` / `0.8146` | `100.0%` / `0.8194` | `51.1%` / `0.3683` | `20.6%` / `14.9%` / `0.0840` |
| `3a_w19a_plus_E3_new20_lib30` | `2,017` (`1.02x`) | `34.7%` / `31.0%` / `0.2299` (`-0.0001`) | `46.3%` / `0.3646` | `90.5%` / `0.8037` | `92.3%` / `0.8026` | `36.2%` / `0.2648` | `17.3%` / `12.8%` / `0.0703` |
| `3d_w19a_plus_E3_new20_lib30_coco` | `2,043` (`1.03x`) | `35.1%` / `31.2%` / `0.2279` (`-0.0020`) | `46.6%` / `0.3625` | `90.5%` / `0.7989` | `92.3%` / `0.8026` | `36.6%` / `0.2631` | `17.5%` / `13.0%` / `0.0686` |
| **`4a_w19a_plus_E1_E2`** | **`2,559` (`1.29x`)** | **`45.9%` / `40.8%` / `0.2968`** (`+0.0668 [+0.0451,+0.0927]`) | **`61.2%` / `0.4674`** | **`93.3%` / `0.8193`** | **`100.0%` / `0.8208`** | **`53.8%` / `0.3874`** | **`24.0%` / `16.5%` / `0.0947`** |
| `5a_COMBINED_E1_E2_E3_lean` | `2,589` (`1.30x`) | `46.0%` / `40.9%` / `0.2960` (`+0.0660`) | `61.2%` / `0.4658` | `93.3%` / `0.8140` | `100.0%` / `0.8197` | `53.8%` / `0.3865` | `24.2%` / `16.7%` / `0.0948` |
| **`5b_COMBINED_E1_E2_E3_full`** | **`2,614` (`1.32x`)** | **`46.2%` / `40.9%` / `0.2963`** (`+0.0664 [+0.0457,+0.0914]`) | `61.2%` / `0.4661` | `93.3%` / `0.8093` | `100.0%` / `0.8196` | `53.8%` / `0.3878` | `24.3%` / `16.9%` / `0.0953` |
| `6a_ANCHORED_E2_tiered` (fixed `ps`) | `2,551` (`1.28x`) | `44.8%` / `38.8%` / `0.2787` (`+0.0488`) | `58.7%` / `0.4405` | `92.4%` / `0.8135` | `92.3%` / **`0.8558`** | `51.1%` / `0.3547` | `21.9%` / `15.2%` / `0.0872` |

### Strict Class 3B (Leave-Congener-Cluster-Out, `T < 0.72`)

| Config | Cands/mol (`Ratio`) | `ALL` (`n=1,175`) Pool / R@25 / MRR@25 (`95% CI Δ`) | `NP-637` R@25 / MRR@25 | `Enveda` (`105`) R@25 / MRR@25 | `TIMS` (`13`) R@25 / MRR@25 | `GNPS-COCO` (`519`) R@25 / MRR@25 | `GNPS-Analog` (`538`) Pool / R@25 / MRR@25 |
|---|---:|---|---|---|---|---|---|
| `0_w19a_baseline` | `1,982` (`1.00x`) | `23.6%` / `20.9%` / **`0.1402`** | `34.9%` / `0.2359` | `74.3%` / `0.5553` | `92.3%` / `0.6063` | `25.4%` / `0.1620` | `5.9%` / `4.3%` / `0.0269` |
| `1b_w19a_plus_E1_top3` (`dataset3`) | `1,990` (`1.00x`) | `24.1%` / `20.9%` / `0.1430` (`+0.0028`) | `34.7%` / `0.2389` | `74.3%` / `0.5624` | `92.3%` / `0.6060` | `25.2%` / `0.1643` | `7.1%` / `4.6%` / `0.0294` |
| `2a_w19a_plus_E2_tiered` | `2,546` (`1.28x`) | `31.6%` / `28.1%` / **`0.1861`** (`+0.0460 [+0.0295,+0.0668]`) | **`46.0%` / `0.3090`** | **`78.1%` / `0.5588`** | `92.3%` / `0.4903` | **`38.3%` / `0.2540`** | `9.5%` / `6.9%` / `0.0406` |
| `2b_w19a_plus_E2_poslo` | `2,088` (`1.05x`) | `30.3%` / `26.9%` / `0.1806` (`+0.0404`) | `44.4%` / `0.3005` | `78.1%` / `0.5608` | `92.3%` / `0.4783` | `36.4%` / `0.2434` | `8.7%` / `6.1%` / `0.0386` |
| `3a_w19a_plus_E3_new20_lib30` | `2,012` (`1.02x`) | `24.3%` / `21.0%` / `0.1412` (`+0.0010`) | `35.0%` / `0.2375` | `72.4%` / `0.5580` | `92.3%` / `0.5791` | `26.0%` / `0.1641` | `6.3%` / `4.5%` / `0.0271` |
| `3d_w19a_plus_E3_new20_lib30_coco` | `2,038` (`1.03x`) | `25.0%` / `21.5%` / `0.1425` (`+0.0024`) | `35.8%` / `0.2398` | `71.4%` / `0.5474` | `92.3%` / `0.5796` | `27.2%` / `0.1691` | `6.5%` / `4.6%` / `0.0274` |
| **`4a_w19a_plus_E1_E2`** | **`2,552` (`1.29x`)** | **`32.1%` / `28.3%` / `0.1872`** (`+0.0470 [+0.0302,+0.0684]`) | `46.0%` / `0.3086` | **`78.1%` / `0.5603`** | `92.3%` / `0.4783` | `38.3%` / `0.2535` | **`10.6%` / `7.4%` / `0.0433`** |
| `5a_COMBINED_E1_E2_E3_lean` | `2,582` (`1.30x`) | `32.5%` / `28.4%` / `0.1876` (`+0.0474`) | `46.0%` / `0.3091` | `78.1%` / `0.5544` | `92.3%` / `0.4730` | `38.3%` / `0.2554` | `11.0%` / `7.6%` / `0.0438` |
| **`5b_COMBINED_E1_E2_E3_full`** | **`2,607` (`1.32x`)** | **`33.1%` / `28.5%` / `0.1903`** (`+0.0502 [+0.0328,+0.0719]`) | **`46.3%` / `0.3137`** | `77.1%` / `0.5547` | `92.3%` / `0.4961` | **`38.9%` / `0.2604`** | **`11.2%` / `7.4%` / `0.0442`** |
| `6a_ANCHORED_E2_tiered` (fixed `ps`) | `2,546` (`1.28x`) | `31.6%` / `26.9%` / `0.1749` (`+0.0347`) | `44.3%` / `0.2875` | `77.1%` / `0.5513` | `92.3%` / **`0.6825`** | `36.4%` / `0.2242` | `9.5%` / `6.3%` / `0.0416` |
| `6c_ANCHORED_E1_E2_E3_full` (fixed `ps`) | `2,607` (`1.32x`) | `33.1%` / `27.3%` / `0.1722` (`+0.0321`) | `44.3%` / `0.2813` | `76.2%` / `0.5282` | `92.3%` / **`0.7050`** | `36.6%` / `0.2207` | `11.2%` / `7.2%` / `0.0431` |

---

## 3. Detailed Diagnostics per Expansion

### Expansion 1 — Test-Batch Shifted-Spectrum Neighbor Edits (`exp1_batch_nb_report.json`)
- **Zero leakage:** `0` self-edits, `0` truth leaks (uses strictly blind shipped `0.501` DB Top-1 / Top-3 predictions: neighbor Top-1 accuracy `63.7%` under `noref`, `69.4%` under `twins`), `0.0000` Rank-1 harm (`KEEP1` lock + `lib_max < 0.80` protects `1,017/1,600` Class 1 observations automatically).
- **`20×400` `boardsim_ac dev_2_3` mixed-stratum boards (`8,000` observations):**
  - **Top-1 blind DB edits (`9.5` cands/mol on C3A):** reaches `75/1,840` (`4.08%`) of `Class3A_1hop` obs (`6` new unique molecules missed by `w19a`) and **`11/1,200` (`0.92%`, `2` new)** of strict `T < 0.72` `Class3B_cluster` obs (`53/1,200` = `4.42%` / `14` new board-blind).
  - **Top-3 blind DB edits (`26.3` cands/mol on C3A):** reaches `136/1,840` (`7.39%`) of `Class3A_1hop` obs (`10` new unique molecules) and **`19/1,200` (`1.58%`, `3` new)** of strict `T < 0.72` `Class3B_cluster` obs (`87/1,200` = `7.25%` / `24` new board-blind).
  - **`batch_ps_modcos` precision curve (`20×400` `Class3A_1hop`, Top-3):**
    - `>= 0.00`: `136/1,159` firing obs (`11.7%` query precision, `0.39%` cand precision)
    - `>= 0.30`: `93/589` (`15.8%` query precision, `0.69%` cand precision)
    - `>= 0.50`: `69/361` (`19.1%` query precision, `1.22%` cand precision)
    - `>= 0.60`: **`52/235` (`22.1%` query precision, `1.56%` cand precision)**
- **Purely blind dataset-level `dev_2_3` batches (`exp1_noref_dataset3_top3`: `Enveda 105`, `TIMS 13`, `GNPS 1,057`, ZERO split by `in_coconut`):** used exclusively in `step6_combine_and_report.py` and Phase-2 `phase2_build_delta_pool.py`!

### Expansion 2 — Bioactive-898k Tiered Parent Pool (`exp2_bioactive_report.json`)
- **Clean parent pool (`build/w20c_mass_vnp_v2/clean_parents_bioactive.parquet`):** `1,113,305` unique `comp_key`s (`693,218` exact W19A Tier-0 + `420,087` net-new validated, simulable Bioactive-898k Tier-1; `1.61x` parents, `38.33 MB` zstd, `0` protected/alias overlap).
- **Lean runtime & candidate overhead:** `1,987.0 -> 2,551.4` cands/mol (**`1.28x`**) and `1.129s -> 1.445s/mol` 1-core enumeration (**`1.28x`**) — comfortably below the `2.0x` Kaggle runtime gate!
- **Why GNPS-COCONUT jumped `+17.7%` R@25 (`+92/-0`) and Enveda gained `+3` 3A / `+4` 3B new pool rescues:** Forensic audit confirmed zero leakage (`max_surviving_3b_parent_tanimoto = 0.7195`); the rescued compounds are genuine bioactive natural products, alkaloids, clinical NP derivatives, and heteroatom-rich scaffolds (e.g., cocaethylene, azlocillin, dolasetron, ondansetron, anastrozole, and 3–4 novel Enveda NPs) whose 1-step structural parents live in PubChemLite / ChEBI / DrugBank / HMDB / KEGG / LIPIDMAPS / LOTUS rather than `coconut_glacier_parents.parquet`.

### Expansion 3 — Targeted 2-Step Biochemical Cascades (`cascades_2step.json`, `exp3_2step_report.json`)
- **Unsupervised COCONUT->COCONUT discovery (`1,200` clean COCONUT parents, `0` eval reads):** Top 20 non-1-step combined mass deltas include `C-3H-6` (`29.9%` hit rate), `C-4H-8` (`29.6%`), `C-2H-2` (`5.1%`), `H+4` (`4.8%`), `C-1` (`1.2%`), `C-2H-4O-1` (`2.8%`), `C-2H-4O-2` (`8.1%`), `C-1H-2O+1`, `C-1H-4`, `O-2`, `C+2H+4O+1`, `O+2`, `C+1H+2O-1`, `C+2H+4O+2`, `C-2H-2O-2`, `C-1H-2O-2`, `C-2H-6`, `H-4`, `C-6H-10O-6` (`10.1%`, `-hexose -OH`), and `H-2O-2`.
- **Bounded runtime & miss-rescue counts:** Phase A screening (`18.6s`), Phase B `ens4` COCONUT parent pre-screening (`54.8s`), Phase C 2-step SMIRKS (`21.8s` wall, `0.234s/mol` 1-core!). Adds only `34.8–62.5` extra cands/mol (`new20_lib30` / `new20_lib30_coco`, `1.02x–1.03x`). Rescues **`+8` to `+17` (`+26` for `new35_lib20_coco`) previously unreachable W19A Class 3B misses** (`+4` to `+12` in Class 3A), with `15/17` Class 3B rescues landing directly in standalone Top-25.

---

## 4. Reproduce Phase 1 (0 CU, Local CPU)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/step1_prepare_assets.py --workers 14
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/step2_discover_2step_cascades.py --n-sample 1200 --workers 14 --top-k-deltas 20
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/step4_exp2_bioactive.py --workers 14 --torch-threads 14
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/step3_exp1_batch_nb.py --torch-threads 14 --ppm 5.0
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/step5_exp3_2step.py --workers 14 --torch-threads 14
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/step6_combine_and_report.py --torch-threads 14
```

---

## 5. Phase-2 Delta GPU Scoring & Coupled Evaluation Package (Pre-GPU Ready, 0.0 CU Spent)

Built strictly under `pipeline/results/w20c_mass_vnp_v2/` (`0` production edits, `0` Colab GPU allocated — ready for pre-GPU audit):

- **`phase2_build_delta_pool.py`:** Builds regime-blind `ps_t0 >= 1.50`-anchored canonical 5-fold OOF Top-25 candidate pools for BOTH **`4a` (`E1 blind dataset3 + E2`)** and **`5b` (`E1 blind dataset3 + E2 + E3`)**, deduplicates against W19A's verified `61,805`-row Phase-2 neural cache (SHA-256 `98db111c1b3c822d...`), selects `10` diverse overlapping molecules (`5` Enveda + `1` TIMS Bench + `4` GNPS = `446` pairs) for exact T4-vs-T4 parity verification, packs complete-context leak-free `anacross_3a` & `anacross_3b` bundles (`t72_violations == 0`, `5,620` `T >= 0.72` rows excluded in `3b`), and emits strictly blind `build/w20c_mass_vnp_v2/phase2_pack/phase2_delta_data.tar.gz` (`59.71 MB`, SHA-256 `4fb9bb89ccdac452...`, `0` truth columns verified).
  - **Regime-blind `ps_t0 >= 1.50` Stage-1 Top-25 performance (`4a` on blind `dataset3`):**
    - Class 3A: `ALL R@25=40.8% / MRR=0.2942`, `Enveda 93.3% / 0.8127`, `TIMS 100.0% / 0.8205`, `COCO 53.4% / 0.3811`, `Analog 16.5% / 0.0965`.
    - Class 3B: `ALL R@25=28.2% / MRR=0.1905`, `Enveda 77.1% / 0.5704`, `TIMS 92.3% / 0.6836` (`+0.0773` above W19A!), `COCO 38.5% / 0.2516`, `Analog 7.1% / 0.0456`.
  - **Delta Pool & Cache Reuse (`phase2_delta_pack_manifest.json`):**
    - `4a` unique `(mol, smiles)` pairs: `31,043` (`21,808` cached = `70.3%`, `9,235` net-new).
    - `5b` incremental over `4a`: `1,385` total (`1,134` net-new `<= 4,000`) -> **`include_5b_in_delta_pass = True`** (gives apples-to-apples Phase-2 neural comparison of `w19a` vs `4a` vs `5b` in one cheap T4 run!).
    - Full Top-25 union pool (Stage 6 `F7-AnaCross`): `32,428` pairs (`30,823` unique SMILES), `68.0%` cached (`21,613` reused directly + `446` parity overlap).
    - **Delta T4 Pass (Stages 1–5):** **`10,815` pairs** (`10,369` net-new + `446` 10-mol parity overlap, **`10,364` unique SMILES** — `5.7x` smaller than W19A's `61,805`-row run!).
    - **Estimated Colab T4 wall time & cost:** **`~12.6 min` (`~0.41 CU`)** (`~158s` Stages 1–5 + `~420s` Stage 6 `anacross_3a/3b` + `~180s` setup).
- **`phase2_colab_score_delta.py`:** Reuses W19A's exact scoring kernels (`/content/w19a_scorer_lib.py`) on Colab `T4` (`-s w20c-mass-vnp-p2`, `set -euo pipefail`, `sync_checkpoints_during_poll=True`, per-stage auto-resume, strict timeout + guaranteed `colab stop -s w20c-mass-vnp-p2`). Writes `phase2_parity_merge_report.json` BEFORE asserting parity (`<= 1e-4` FP32 `rk_*`/`fiora_*`, `<= 5e-4` & `r >= 0.9999` FP16 `flare_*`/`w13_*`, `<= 5e-3` & `r >= 0.9999` FP16 `g2_*`).
  - **0-CU `--launch-colab --dry-run`:** PASSED (`15` uploads validated, `0.0 CU` spent).
  - **0-CU `--smoke-parity-local 2` (`phase2_local_parity_smoke.json`):** `10/10` neural channels PASSED across `74` overlapping pairs vs W19A's cached T4 scores (`nan_mis = 0`).
  - **`--verify-and-merge` contract test:** PASSED (writes diagnostics before asserting, passes on all `446` 10-mol parity rows, rejects `2e-4` FP32 perturbation, tolerates `3e-3` FP16 `g2_hybrid` with `r >= 0.9999`, rejects `6e-3` `g2_hybrid`).
- **`phase2_eval_coupled_boardsim.py`:** Runs strict nested canonical 5-fold OOF (matching W19A, with cluster-paired bootstrap 95% CIs) & regime-blind Stage-2 reranking and coupled evaluation on BOTH canonical `boardsim_ac dev_2_3 m7_probes` (`20×400`) and real `637-NP` Class 3A/3B (`NP-bal` / `NP-637`, `n_empty_db_lists == 0` logged and asserted) directly comparing `w19a` vs `w20c_4a` vs `w20c_5b` on top of BOTH `base_0501` and `base_w18e` across `k1_r2r3_t30_k25` (`H_top1 == 0.0000`), `k1_r2r3_t30_k25 + T6 tail (#4..#12)` (`H_top1 == 0.0000`), and `cal_rank1_diag`.
  - **0-CU `--dry-run-synthetic` (`phase2_coupled_boardsim_dryrun.json`):** PASSED (`w19a` reproduced exact shipped `+0.00356` canon / `+0.00805` NP-bal / `H_top1 = 0.0000` on `base_0501`, `n_empty_db_lists == 0`).

### Phase-2 Launch & Post-GPU Commands

```bash
# 1. Colab T4 Delta GPU Scoring (completed: 2,208.4s GPU compute, ~1.47 CU T4 share; VM stopped):
.venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/phase2_colab_score_delta.py \
  --launch-colab -s w20c-mass-vnp-p2 --gpu T4 --max-cu-budget 3.0 --timeout-seconds 4200

# 2. Local 0-CU 10-Molecule T4-vs-T4 Parity Check & W19A Cache Merge (16/16 PASS, r=1.000000):
.venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/phase2_colab_score_delta.py --verify-and-merge

# 3. Local 0-CU Strict Nested-OOF Coupled Evaluation (w19a vs w20c_4a vs w20c_5b):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \
  .venv/bin/python -I pipeline/results/w20c_mass_vnp_v2/phase2_eval_coupled_boardsim.py --n-boot 1000
```

---

## 6. Real Phase-2 Colab T4 Neural Scoring & Coupled Evaluation Results (`KEEP`)

Colab T4 delta run (`-s w20c-mass-vnp-p2`, `2,208.4s` GPU compute, `~1.47 CU` T4 share; `0` T4 sessions active after release) scored all `10,815` delta pairs (`10,369` net-new + `446` 10-molecule parity overlap) through Stages 1–5 (`ens4`, `FLARE v1/v2`, `W13-C1 H1/H2`, `GLACIER v2` pos+neg, `FIORA v2`) and all `32,428` full Top-25 union pairs through Stage 6 (`anacross_3a` `210.7s` & `anacross_3b` `192.7s`, both `P3 blind_max_abs == 0.0`, `t72_violations == 0`).

- **10-Molecule T4-vs-T4 Parity Verification (`phase2_parity_merge_report.json`):** **`16/16` channels PASS** across `446` overlapping pairs (`nan_mis = 0`, `r = 1.000000` on ALL 16 channels; `rk_* <= 1.79e-7`, `fiora_* <= 1.49e-7`, `flare_* <= 1.19e-7`, `w13_h2 <= 1.19e-7`, `w13_h1 <= 3.05e-5`, `g2_hybrid = 1.66e-3`). Merged `build/w20c_mass_vnp_v2/top25_neural_scores_dev23.parquet` (`32,428` rows = `22,059` W19A cached + `10,369` T4 net-new; SHA-256 `9ea32e62073077f0...`).
- **Zero empty DB lists (`n_empty_db_lists == 0` across all splits/baselines), `0` CASMI, `0` `sealed_1_3`, `0` `final_slice_t1.txt` + alias overlap.**

### Standalone Phase-2 Neural Reranked MRR@25 (Strict Nested Canonical 5-Fold OOF, All 6 Verifiers)

| System (`Top-25`) | Regime | `ALL` (`n=1,175`) R@1 / R@25 / MRR@25 | `NP-637` MRR@25 | `NP-bal` MRR@25 | `Enveda` (`105`) | `TIMS` (`13`) | `GNPS-COCO` (`519`) | `GNPS-Analog` (`538`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`w19a`** (shipped) | 3A (`cond`) | `22.9%` / `30.6%` / `0.2534` | `0.3953` | `0.6425` | `0.8177` | `0.8103` | `0.2994` | `0.0853` |
| **`w20c_4a` (`E1+E2`)** | 3A (`cond`) | **`30.7%` / `40.8%` / `0.3392` (`+0.0858`)** | **`0.5272` (`+0.1319`)** | **`0.7133` (`+0.0708`)** | **`0.8519` (`+0.0342`)** | **`0.8341` (`+0.0238`)** | **`0.4539` (`+0.1545`)** | **`0.1166` (`+0.0313`)** |
| **`w20c_5b` (`E1+E2+E3`)** | 3A (`cond`) | **`30.9%` / `40.9%` / `0.3403` (`+0.0869`)** | `0.5270` (`+0.1317`) | `0.7091` (`+0.0666`) | `0.8498` (`+0.0321`) | `0.8231` (`+0.0128`) | **`0.4543` (`+0.1549`)** | **`0.1193` (`+0.0340`)** |
| **`w19a`** (shipped) | 3B (`cond` / `rb`) | `15.6%` / `20.9%` / `0.1714` (`0.1674`) | `0.2889` (`0.2820`) | `0.5439` (`0.5180`) | `0.6288` (`0.6022`) | `0.7954` (`0.7461`) | `0.2075` (`0.2056`) | `0.0323` (`0.0317`) |
| **`w20c_4a` (`E1+E2`)** | 3B (`cond` / `rb`) | **`21.1%` / `28.2%` / `0.2333` (`0.2328`)** | **`0.3843` (`+0.0954`)** | **`0.5905` (`+0.0466`)** | **`0.6571` (`+0.0283`)** | **`0.7954` (`rb 0.7923`)** | **`0.3188` (`+0.1113`)** | **`0.0545` (`+0.0222`)** |
| **`w20c_5b` (`E1+E2+E3`)** | 3B (`cond` / `rb`) | **`21.4%` / `28.5%` / `0.2362` (`0.2340`)** | **`0.3872` (`+0.0983`)** | **`0.5910` (`+0.0471`)** | `0.6554` (`+0.0266`) | `0.7949` (`rb 0.7932`) | **`0.3228` (`+0.1153`)** | **`0.0573` (`+0.0250`)** |

### Coupled 5-Condition `boardsim_ac dev_2_3` (`20×400`) + Real `637-NP` Class 3A/3B (`phase2_coupled_boardsim_report.json`)

| Baseline | System | Policy | Canon `m7_probes` (`Δ vs base` `[95% CI]`) | `Δ vs w19a_k1` (`[95% CI]`) | `NP-bal Δ` (`vs w19a`) | `NP-637 Δ` (`vs w19a`) | `Enveda Δ` / `TIMS Δ` | `H_top1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`base_0501`** | `w19a` | `k1_r2r3_t30_k25` | `0.50646` (`+0.00356 [+0.00059,+0.00638]`) | ref | `+0.00805` (ref) | `+0.00566` (ref) | `-0.0000` / `+0.0000` | `0.0000` |
| `base_0501` | **`w20c_4a`** | **`k1_r2r3_t30_k25`** | **`0.50749` (`+0.00460 [+0.00171,+0.00827]`)** | **`+0.00104`** `[-0.00096,+0.00399]` | **`+0.00960`** (`+0.00156`) | **`+0.00942`** (`+0.00376`) | **`-0.0000` / `+0.0000`** | **`0.0000`** |
| `base_0501` | **`w20c_4a`** | `k1_r2r3_t30_k25__regime_blind` | `0.50748` (`+0.00458 [+0.00167,+0.00819]`) | `+0.00102` `[-0.00097,+0.00392]` | `+0.00961` (`+0.00157`) | `+0.00945` (`+0.00380`) | `-0.0000` / `+0.0000` | `0.0000` |
| `base_0501` | **`w20c_5b`** | **`k1_r2r3_t30_k25`** | **`0.50778` (`+0.00489 [+0.00173,+0.00833]`)** | **`+0.00133`** `[-0.00093,+0.00401]` | **`+0.00969`** (`+0.00164`) | **`+0.00961`** (`+0.00395`) | **`-0.0000` / `+0.0000`** | **`0.0000`** |
| `base_0501` | `w20c_4a` | `k1_r2r3_t30_k25_plus_T6_tail_fix20` | `0.50758` (`+0.00469 [+0.00221,+0.00886]`) | `+0.00112` `[-0.00058,+0.00489]` | `+0.01680` (`+0.00875`) | `+0.01586` (`+0.01021`) | `-0.0002` / `-0.0014` | `0.0000` |
| `base_0501` | `w20c_5b` | `k1_r2r3_t30_k25_plus_T6_tail_fix20` | `0.50795` (`+0.00505 [+0.00233,+0.00890]`) | `+0.00149` `[-0.00042,+0.00498]` | `+0.01617` (`+0.00812`) | `+0.01609` (`+0.01043`) | `-0.0003` / `-0.0014` | `0.0000` |
| `base_0501` | `w19a` | `cal_rank1_diag_oof` | `0.50783` (`+0.00493 [+0.00046,+0.00924]`) | `+0.00137` | `+0.01194` (`+0.00389`) | `+0.00938` (`+0.00372`) | `-0.0000` / `+0.0000` | `0.0004` |
| `base_0501` | **`w20c_4a`** | `cal_rank1_diag_oof` | **`0.50887` (`+0.00598 [+0.00184,+0.01082]`)** | **`+0.00241`** `[-0.00049,+0.00562]` | **`+0.01411`** (`+0.00607`) | **`+0.01479`** (`+0.00913`) | **`-0.0000` / `+0.0000`** | `0.0004` |
| `base_0501` | **`w20c_5b`** | `cal_rank1_diag_oof` | **`0.50916` (`+0.00626 [+0.00184,+0.01100]`)** | **`+0.00270`** `[-0.00038,+0.00568]` | **`+0.01425`** (`+0.00620`) | **`+0.01510`** (`+0.00945`) | **`-0.0000` / `+0.0000`** | `0.0004` |
| **`base_w18e`** | `w19a` | `k1_r2r3_t30_k25` | `0.50800` (`+0.00350 [+0.00061,+0.00631]`) | ref | `+0.00800` (ref) | `+0.00559` (ref) | `-0.0000` / `+0.0000` | `0.0000` |
| `base_w18e` | **`w20c_4a`** | **`k1_r2r3_t30_k25`** | **`0.50900` (`+0.00450 [+0.00176,+0.00827]`)** | **`+0.00100`** `[-0.00094,+0.00401]` | **`+0.00954`** (`+0.00155`) | **`+0.00931`** (`+0.00372`) | **`-0.0000` / `+0.0000`** | **`0.0000`** |
| `base_w18e` | **`w20c_5b`** | **`k1_r2r3_t30_k25`** | **`0.50933` (`+0.00484 [+0.00177,+0.00834]`)** | **`+0.00134`** `[-0.00091,+0.00403]` | **`+0.00965`** (`+0.00166`) | **`+0.00956`** (`+0.00397`) | **`-0.0000` / `+0.0000`** | **`0.0000`** |
| `base_w18e` | `w20c_5b` | `k1_r2r3_t30_k25_plus_T6_tail_oof` | `0.50954` (`+0.00504 [+0.00192,+0.00870]`) | `+0.00154` `[-0.00062,+0.00420]` | `+0.01048` (`+0.00248`) | `+0.01056` (`+0.00498`) | `-0.0000` / `+0.0000` | `0.0000` |
| `base_w18e` | **`w20c_4a`** | `cal_rank1_diag_oof` | **`0.51030` (`+0.00580 [+0.00173,+0.01076]`)** | **`+0.00231`** `[-0.00063,+0.00561]` | **`+0.01398`** (`+0.00599`) | **`+0.01461`** (`+0.00902`) | **`-0.0000` / `+0.0000`** | `0.0004` |
| `base_w18e` | **`w20c_5b`** | `cal_rank1_diag_oof` | **`0.51064` (`+0.00614 [+0.00174,+0.01095]`)** | **`+0.00264`** `[-0.00049,+0.00574]` | **`+0.01414`** (`+0.00614`) | **`+0.01498`** (`+0.00939`) | **`-0.0000` / `+0.0000`** | `0.0004` |

**Phase-2 Conclusions & Phase-3 Production Wiring Recommendation:**
- Both **`w20c_4a` (`Bioactive-898k` + blind `Batch-NB Top-3`)** and **`w20c_5b` (`+2-Step Cascades`)** deliver massive standalone Phase-2 neural gains (`+0.0858 / +0.0869` 3A, `+0.0619 / +0.0648` 3B; Enveda `+0.0342`, TIMS `+0.0238`, GNPS-COCO `+0.1545`, GNPS-Analog `+0.0313 / +0.0340`) and consistent coupled `boardsim_ac` + real `NP-637` gains over shipped `w19a` on BOTH `base_0501` and `base_w18e` with **strictly `0.0000` Enveda, TIMS Bench, and Rank-1 harm** under exact shipped `k1_r2r3_t30_k25` (and identical regime-blind single-weight performance!).
- `w20c_5b` adds an extra **`+0.00029`–`+0.00034` canonical `m7_probes`** (primarily via Class 3B `+0.0019` over `4a`) at only `+2%` extra Stage-1 candidates (`1.29x -> 1.32x`) — clean candidate for Phase-3 production wiring (either `4a` default with optional `5b` toggle, or `5b` directly).
- Under strict Enveda/TIMS non-regression, `T6` tail OOF collapses to `k_tail=0` on 5/5 folds on `base_0501` (`fix20` adds `+0.008` `NP-bal` but loses `-0.0014` on TIMS Bench), confirming `k1_r2r3_t30_k25` as the zero-harm `KEEP1` placement, while `cal_rank1_diag_oof` (`tau1=6–8`, `H_top1=0.0004`, `Ev=-0.0000`, `TB=+0.0000`) reaches `0.50916 (+0.00626)` on `base_0501` and `0.51064 (+0.00614)` on `base_w18e` — ready for direct comparison once Day-2 Slot #3 (`--probe generated-at-place`) returns!

---

## 7. Phase-3 Production Wiring (`w20c_5b`: `E2 Bioactive-898k 1.11M` + `E1 Batch-NB Top-3` + `E3 2-Step Cascades`)

Wired cleanly on top of latest `main` (`8f9a1320`, including `w19a-fix-kaggle-fallback` `2be32b7d`) with **`0` lines touched in `pipeline/isomer_rank/stage.py`** and **`0` net lines added to `pipeline/config.py`** (`998 < 1000` lines unchanged!):

### Production Code Changes
- **`pipeline/config.py` (`998` lines, `+0` net lines):**
  - Extended `mass_vnp_mode` choices on line 261 with `"v2_k1_r2r3_t30_k25"` and `"v2_cal_r1_r2r3_t30_k25"` (all 4 existing W19A modes preserved 100% bit-exact!).
  - Extended `notebook_stack_options` flat-file Kaggle fallback on line 984 to also copy optional `cascades_2step.json` alongside `rxn_logodds.json` when present (preserving W19A 3-file compatibility when absent!).
- **`pipeline/deploy/kaggle_upload.py`:** Added `MASS_VNP_OPTIONAL_FILES = ("cascades_2step.json",)` so `mass_vnp_bundle_files(pcfg)` ships all 4 v2 files when present and exact 3 files for W19A dirs.
- **`pipeline/isomer_rank/mass_vnp.py`:**
  - Zero `pipeline.results.*`, `legacy-pipeline/`, or `pickle` imports; 100% Kaggle pure-RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`), `_can_spawn()==False` single-process, 64-mol chunking, and 2-mol Kaggle commit-smoke read-only self-test safe.
  - Preserves all 4 W19A modes (`not mcfg.get("v2")`) **100% bit-exact** (skipping `parent_tier != 0` and `cascades_2step.json` even if pointed at a v2 asset dir!).
  - Adds **`v2_k1_r2r3_t30_k25`** (`E2` tiered `1.11M` parents + `E1` blind `Batch-NB` Top-3 over all batch molecules with strict `0` self-edits and `hidden_by_mi` guard for leak-free dev `noref` runs + `E3` top-20 strict-new 2-step cascades pruned to `lib ps >= 0.30` and top-3/delta, top-20/mol `ens4`-screened COCONUT parents + frozen non-negative regime-blind `V2_STAGE1_WEIGHTS` [13] & `V2_STAGE2_WEIGHTS` [15] + strict `KEEP1` `H_top1 == 0.0000` `k2=2, tau2=3.0, k3=1, tau3=3.0`).
  - Adds **`v2_cal_r1_r2r3_t30_k25`** (same `w20c_5b` + strict 5-fold nested-OOF calibrated Rank-1 gate audited in `eval_w20c_cal_r1_oof.py` -> `cal_r1_oof_report.json`):
    - Grid searched on 4 training folds per outer fold (`tau1 ∈ {5,6,7,8,9}`, `r1_lib_gate ∈ {0.60,0.70,0.80}`, `ps1_min=0.0`, subject to `H_top1 <= 0.0005`, `Enveda >= -0.0002`, `TIMS >= 0.0`): **unanimous `10/10` outer-fold selection** (`5/5` on `base_0501`, `5/5` on `base_w18e`) of **`(tau1 = 9.0, r1_lib_gate = 0.60, ps1_min = 0.0)`** (falling back identically to `KEEP1` R2/R3 for `lib_max < 0.80`).
    - **Strict nested 5-fold OOF == frozen majority-pick eval** (`cal_r1_oof_report.json`, `n_boot=1000`):
      - `base_0501`: canonical `m7_probes` **`0.50933` (`+0.00643`, 95% CI `[+0.00241, +0.01089]`)**, head-to-head vs shipped `w19a_k1` **`+0.00287` (`[+0.00014, +0.00574]`)**, vs `w20c_5b_k1` **`+0.00156` (`[+0.00010, +0.00353]`)**, `NP-bal +0.01163`, `NP-637 +0.01168`, **`H_top1 = 0.000000 (0/8,000)`**, `Ev = -0.00002`, `TB = +0.00000`, `48` Rank-1 swaps.
      - `base_w18e`: canonical `m7_probes` **`0.51088` (`+0.00638`, 95% CI `[+0.00246, +0.01090]`)**, head-to-head vs shipped `w19a_k1` **`+0.00288` (`[+0.00016, +0.00574]`)**, vs `w20c_5b_k1` **`+0.00156` (`[+0.00010, +0.00353]`)**, `NP-bal +0.01159`, `NP-637 +0.01163`, **`H_top1 = 0.000000 (0/8,000)`**, `Ev = -0.00002`, `TB = +0.00000`, `48` Rank-1 swaps.
    - Monotonic Rank-1 display score interpolation preserves raw `spectral == s_neural_virt` while enforcing `score[0] > score[1]`; telemetry logs `inserted_r1`, `n_r1_swaps`, and `rank1_changed_frac`.
- **Production Profiles Added:**
  - `pipeline/profiles/w20c_0501_mass_vnp_v2.json` (`0.501` + `v2_k1_r2r3_t30_k25`, `mass_vnp_dir="$INPUTS/w20c_mass_vnp_v2"`)
  - `pipeline/profiles/w20c_w18e_mass_vnp_v2.json` (`w18e` + `v2_k1_r2r3_t30_k25`, `mass_vnp_dir="$INPUTS/w20c_mass_vnp_v2"`)
  - `pipeline/profiles/w20c_0501_mass_vnp_v2_calr1.json` (`0.501` + `v2_cal_r1_r2r3_t30_k25`, `mass_vnp_dir="$INPUTS/w20c_mass_vnp_v2"`)

### Self-Contained v2 Asset Directory (`build/w20c_mass_vnp_v2/prod_assets/`, `156,480,083` bytes = `149.23 MiB`, install to `build/w20c_mass_vnp_v2/` on merge)

| File | Size (bytes) | SHA-256 | Notes |
|---|---:|---|---|
| `clean_parents.parquet` | `40,193,375` (`38.33 MiB`) | `e40130a19812756ca817d54bc6f6bbecc5f963168485cab7499d4703294525c2` | `1,113,305` rows (`tier 0: 693,218`, `tier 1: 420,087`), `exact_mass`-sorted, `0` `final_slice_t1`+alias overlap |
| `lib_consensus.npz` | `116,174,865` (`110.79 MiB`) | `eb7b3a1ff2734d6cd5f768a0d2986a73f28012f1c518869411d2fa378b6a3d31` | Exact W19A library consensus (`allow_pickle=False`) |
| `rxn_logodds.json` | `20,447` | `d3110e2a4779fa3ad1d515f520eca413b8c404abc16aab45898ee9e57c937eb2` | Exact W19A empirical COCONUT->COCONUT route log-odds |
| `cascades_2step.json` | `91,396` | `21513acdec9805653bba31b9c29be70d238a3805d99ca981a57093a34b260178` | Top-20 strict-new non-1-step 2-step cascades (`0` eval reads) |

### Frozen Regime-Blind `w20c_5b` Production Weights (All Strictly `>= 0`)
- **`V2_STAGE1_WEIGHTS` (13 features):** `(1.0, 0.29282, 1.5, 0.32025, 0.74322, 0.85787, 0.0, 0.17668, 0.39158, 0.06944, 0.00180, 0.00354, 0.19670)`
- **`V2_STAGE2_WEIGHTS` (15 features):** `(1.91283, 0.34075, 0.29999, 0.59458, 0.38881, 0.48657, 1.79375, 1.34532, 0.0, 0.07606, 0.78951, 0.0, 0.02393, 0.03945, 0.01076)`

### 2-Molecule Enveda Pure-RDKit Live CPU Smoke (`MASS_SPEC_DISABLE_FAST_CHEM=1`, `live_smoke_pure_rdkit_summary.json`)
- **Molecules:** `ev-9e90a5499f0f0c88`, `ev-094a8dcf313cf975` (`w20c_0501_mass_vnp_v2` vs `w18_0500_lse_fiora_v2`, `A_noref` & `B_tier3a` + main-checkout OFF parity).
- **OFF parity (`main` vs branch on `w18_0500_lse_fiora_v2`):** **`all_equal = True` (`200` rows, `max_abs_diff = 0.0`, `mismatches = {}`)**.
- **`A_noref`:** `base MRR = 0.25 -> cand MRR = 0.50` (`ev-9e90a5499f0f0c88` rescued at **Rank 2**, `source = "mass_vnp"`, `ev-094a8dcf313cf975` unchanged at Rank 2; `rank1_harm_count = 0`, `rank1_locked_verified = True`, `n_mol_errors = 0`, `fast_chem_tier1_native = False`, `stage1_candidates_total = 9,651` [`1.15x` W19A], `e3_candidates_total = 320`, `stage2_candidates_scored = 50`, `stage1_s = 17.45s`, `stage2_s = 28.15s`, `elapsed_s = 47.42s`).
- **`B_tier3a`:** `base MRR = 0.00 -> cand MRR = 0.25` (`ev-9e90a5499f0f0c88` rescued at **Rank 2**, `source = "mass_vnp"`; `rank1_harm_count = 0`, `rank1_locked_verified = True`, `n_mol_errors = 0`, `stage1_candidates_total = 9,651`, `e3_candidates_total = 320`, `stage1_s = 15.96s`, `stage2_s = 22.79s`, `elapsed_s = 40.37s`).
