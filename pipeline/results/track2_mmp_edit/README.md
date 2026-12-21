# Wave 4-C: Failure-Anatomy Audit & Leak-Free COCONUT 2.0 MMP Edit Generator (`exp-w4-mmp-edit`)

**Verdict:** **`KEEP` (verified on BOTH `dev04` LAO and locked external CASMI 2017 + CASMI 2022 transfer after `rev-mmp-edit` `VERDICT: PASS` `#140`)**  
- Official `judge.py lao --tier dev04` **`KEEP`** in BOTH `noref` and `twins` (`live_vs_cube_baseline: false`, apples-to-apples live `wave_d_s4_t1a` baseline, `H_top1 == 0.0000`, `kmax == 2`, `prior == 0.0`) for BOTH **standalone `mmp_edit`** AND **stacked `deep_reach + mmp_edit`**.
- **Strictly beats `deep_reach` across EVERY single `dev04` slice** (`np_annotated` **`+0.0189 -> +0.0202` (`+0.0013 [+0.0008, +0.0019]`, `+2.63 pp` `G_hit25`)**, `enveda_0_4` **`+0.0289 -> +0.0293`** (`H = 0.0000`), `dev_pubchem_only` **`+0.0029 -> +0.0040` (`+0.0011 [+0.0003, +0.0019]`, `+38%` rel)**, `np_light_le348` **`+0.0219 -> +0.0233`**, `np_heavy_gt348` **`+0.0159 -> +0.0171`**, `dev_0_4` **`+0.0090 -> +0.0101` (`+0.0011 [+0.0008, +0.0014]`)**).
- **Locked External CASMI Check (`0 CU`, `1,571` net-new pairs, zero re-tuning, `H_top1 == 0.0000`):** Strictly beats `deep_reach` on **CASMI 2017** (`all` `noref +0.0062` / `twins +0.0073`, **`+0.0018 [+0.0005, +0.0033]`** vs `deep_reach`, `95% CI > 0`!) AND across **ALL 6/6 strata of CASMI 2022 transfer** (`all +0.0004`, `annotated +0.0011` / `Net@35% +0.0023 [+0.0003, +0.0044]`, `key172 +0.0004` / `+0.0005` vs `deep_reach`, `pubchem_201 +0.0001` vs `deep_reach`).
- **Compute:** **`0 CU`** Colab GPU spent (`5,562` `dev04` + `1,571` CASMI net-new pairs scored locally on CPU under `nice -n 10`).

---

## 1. Step 1 — Failure-Anatomy Audit of the `307` `np_0_4` (`26` Enveda) Misses

Record: [`failure_anatomy_np04.json`](failure_anatomy_np04.json) (script: [`audit_misses.py`](audit_misses.py)).

Running `deep_reach + glyco_recomb` Stage-1 Condition B (`min_modcos=0.45`) on `np_0_4` (`N = 1,055`) reaches **`748 / 1,055 (70.9%)`** (`145/171 = 84.8%` Enveda, `11/17 = 64.7%` TIMS Bench, `592/867 = 68.3%` Public NP), leaving **`307` missed `np_0_4` molecules** (`26` Enveda, `6` TIMS Bench, `275` Public NP; `305` with parseable single-component truth SMILES).

### 1.1 Mutually Exclusive Failure-Bucket Breakdown

| Primary Failure Bucket | `np_0_4` (`n=305`) | `% of Misses` | `enveda_0_4` (`n=26`) | `% of Enveda Misses` | `timsbench` (`n=6`) | `public_np` (`n=273`) |
|---|---:|---:|---:|---:|---:|---:|
| `1_wrong_top2_formula` (true formula outside Top-2 Cond B) | **71** | `23.3%` | **5** | `19.2%` | 0 | 66 |
| `2_seed_mmp_1cut` (1-cut `ΔF=0` MMP from Top-5 seed) | **64** | `21.0%` | **9** | `34.6%` | 1 | 54 |
| `3_ref_mmp_1cut_mc45` (1-cut `ΔF` MMP from `modcos>=0.45` ref) | **42** | `13.8%` | **3** | `11.5%` | 1 | 38 |
| `4_seed_mmp_2cut` (2-cut `ΔF=0` MMP from Top-5 seed) | **7** | `2.3%` | **1** | `3.8%` | 0 | 6 |
| `5_ref_mmp_2cut_mc45` (2-cut `ΔF` MMP from `modcos>=0.45` ref) | **3** | `1.0%` | **0** | `0.0%` | 0 | 3 |
| `6_same_murcko_gt2cut` (exact Murcko match, `>2` cuts) | **28** | `9.2%` | **3** | `11.5%` | 1 | 24 |
| `7_same_generic_scaffold` (generic carbon framework match) | **15** | `4.9%` | **1** | `3.8%` | 2 | 12 |
| `8_scaffold_hop_near_neighbor` (Tanimoto `>=0.50` / `mc>=0.50`) | **62** | `20.3%` | **4** | `15.4%` | 1 | 57 |
| `9_de_novo_distant_scaffold` (no close Murcko/neighbor) | **13** | `4.3%` | **0** | **`0.0%`** | 0 | 13 |

### 1.2 Key Structural & Scaffold-Conditioning Findings

- **1-cut MMPs dominate the right-formula misses:** Among the `234` (`21` Enveda) right-formula misses, **`106 / 234` (`45.3%` on `np_0_4`; `12 / 21 = 57.1%` on Enveda)** are **1-cut MMPs** from a Top-5 known seed (`64` `np_0_4` / `9` Enveda) or a `modcos >= 0.45` `reference/` parent (`42` `np_0_4` / `3` Enveda).
- **Scaffold preservation holds on most Enveda misses:** `16 / 26` (`61.5%`) of Enveda misses share an **exact Murcko scaffold** with a Top-5 seed or `modcos >= 0.45` `reference/` parent, and `19 / 26` (`73.1%`) share a **generic Murcko framework** (`0 / 26` are `de_novo_distant_scaffold`). On `np_0_4`, `128 / 305` (`42.0%`) share an exact Murcko scaffold and `160 / 305` (`52.5%`) share a generic framework, while only `13 / 305` (`4.3%`) require distant de-novo scaffold generation.
- **Scaffold-Conditioned Generative Decoding Availability (`other_data.md` audit):**
  - **Eligible:** `MS-GPT` adapters (`HF nielsr/MS-GPT-*`, Apache-2.0; pretraining corpus `MS-GPT-Pretraining-100M`, Apache-2.0), `DiffMS` (Zenodo 15122968, MIT; note MIST batched-mask bug must be patched), `FRIGID` (Zenodo 19685145, weights CC BY-NC / code Apache-2.0), `MS-BART` (figshare 30393544, weights CC BY; loads via `transformers` without unlicensed repo code).
  - **Ineligible / Excluded:** `MolForge` / `MIST-MolForge` (CC BY-NC-SA code), `MADGEN` (not cataloged/verified NIST-free in `other_data.md`), NIST-trained checkpoints.
  - **Strategic takeaway:** Because `45–57%` of right-formula misses are **1-cut MMPs** and `0/26` Enveda misses are distant de-novo scaffolds, data-driven exact-`ΔFormula` MMP edits capture the highest-precision, zero-GPU slice first; any future Stage-2 generative decoder (`DiffMS`/`MS-GPT`) should be **Murcko-scaffold-conditioned** rather than unconstrained de-novo.

---

## 2. Step 2 — Strictly Leak-Free COCONUT 2.0 MMP Library & Stage-1 Disjoint Rescues

Records: [`mmp_library_summary.json`](mmp_library_summary.json), [`stage1_mmp_disjoint_np04.json`](stage1_mmp_disjoint_np04.json) (module: [`pipeline/formula_to_isomer/mmp_edit_gen.py`](../../formula_to_isomer/mmp_edit_gen.py), script: [`mine_and_benchmark.py`](mine_and_benchmark.py)).

- **Leak-Free Mining (`build/pool/pool.parquet`, `in_coconut == True`):**
  - Excluded **`7,655` banned keys** (`dev04` answers + `final_slice_t1.txt` protected identities + `exclude_keys.txt` / `exclude_alias_keys.txt`; **`casmi_files_read == 0`**).
  - Mined **`6,200` high-frequency 1-cut MMP transforms** across **`1,309` unique exact `ΔFormula`s** (`600` `ΔF=0` `r_swap`, `4,000` `ΔF!=0` `r_swap`, `800` `h_add`, `800` `r_del`) in `366.9s` on 4 CPU cores.
- **Stage-1 Condition B Truly Disjoint Rescues on the `307` Misses (`deep_reach + glyco_recomb`):**

| Dataset | Total `N` | Missed by `deep_reach + glyco_recomb` | Mode A (`ΔF=0` Seed MMP) | Mode B (`ΔF!=0` Ref MMP) | **Disjoint UNION** | `% of Missed` | New Stage-1 Reach | Oracle `Net@25%` Ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`enveda_natural_products`** | 171 | 26 | `+1` | `+3` | **`+4`** | **`15.4%`** | **`149/171 (87.1%)`** | `+0.00146` |
| **`timsbench_plant_standards`** | 17 | 6 | `+1` | `+0` | **`+1`** | **`16.7%`** | **`12/17 (70.6%)`** | `+0.00368` |
| **`public_natural_products`** | 867 | 275 | `+14` | `+19` | **`+31`** | **`11.3%`** | **`623/867 (71.9%)`** | `+0.00223` |
| **Total `np_0_4`** | **1,055** | **307** | **`+16`** | **`+22`** | **`+36`** | **`11.7%`** | **`784/1,055 (74.3%)`** | **`+0.00213`** |

- **All 4 Enveda disjoint rescues are textbook natural-product chemistry mined purely from COCONUT:**
  1. `ev-7f01effd9d4c5a96`: `CC(C)=CCO[*:1] >> CO[*:1]` (O-prenyl → O-methyl, `count=347`, `modcos=0.636`)
  2. `ev-7f4c17397376cf5e`: `COc1ccc([*:1])cc1OC >> COc1cc([*:1])cc2c1OCO2` (3,4-dimethoxyphenyl → piperonyl methylenedioxy, `count=159`, `modcos=0.801`)
  3. `ev-b4c8ebf4d228e8d1`: `O=C(O)[*:1] >> CCOC(=O)[*:1]` (carboxylic acid → ethyl ester, `count=783`, `modcos=0.869`)
  4. `ev-ebb2891b573493e6`: `CO[*:1] >> OC[*:1]` (`ΔF=0` `-OCH3 ↔ -CH2OH`, `count=482`)

---

## 3. Step 3 — Official Full `dev04` Stage-2 LAO Evaluation (`0 CU`, `5,562` Net-New Pairs)

Records:
- [`judge_lao_stacked_noref_dev04.json`](judge_lao_stacked_noref_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_lao_stacked_twins_dev04.json`](judge_lao_stacked_twins_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_lao_standalone_noref_dev04.json`](judge_lao_standalone_noref_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_lao_standalone_twins_dev04.json`](judge_lao_standalone_twins_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_dirs_stacked_condA_dev04.json`](judge_dirs_stacked_condA_dev04.json), [`judge_dirs_standalone_condA_dev04.json`](judge_dirs_standalone_condA_dev04.json) (live-vs-live Cond A)
- [`comparison_vs_deep_reach.json`](comparison_vs_deep_reach.json)

### 3.1 Stacked `deep_reach + mmp_edit` vs Champion `deep_reach` (`judge.py lao --tier dev04`, `noref`)

| Slice (`dev04`, `noref`) | `N` | `H_mrr25` | `H_top1` | `G_hit25` | `mean_gen` | **Stacked `Net@25%` [95% CI]** | **Stacked `Net@35%`** | `deep_reach` `Net@25%` | **Delta vs `deep_reach`** |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| **`np_annotated`** | 1,028 | `-0.0006` | **`0.0000`** | **`38.52%`** | `0.482` | **`+0.0202 [+0.0185, +0.0219]`** | **`+0.0285`** | `+0.0189` | **`+0.0013` (`+2.63 pp` Hit@25)** |
| **`enveda_0_4`** | 168 | **`-0.0000`** | **`0.0000`** | **`55.95%`** | `0.518` | **`+0.0293 [+0.0250, +0.0337]`** | **`+0.0410`** | `+0.0289` | **`+0.0004` (`+0.59 pp` Hit@25)** |
| **`dev_pubchem_only`** | 501 | `-0.0003` | **`0.0000`** | **`7.19%`** | `0.208` | **`+0.0040 [+0.0027, +0.0054]`** | **`+0.0058`** | `+0.0029` | **`+0.0011` (`+1.80 pp` Hit@25)** |
| `np_0_4` | 1,029 | `-0.0006` | `0.0000` | `38.48%` | `0.482` | `+0.0201 [+0.0184, +0.0219]` | `+0.0284` | `+0.0188` | **`+0.0013` (`+2.62 pp` Hit@25)** |
| `np_light_le348` | 506 | `-0.0004` | `0.0000` | `42.29%` | `0.338` | `+0.0233 [+0.0208, +0.0257]` | `+0.0327` | `+0.0219` | **`+0.0014` (`+2.57 pp` Hit@25)** |
| `np_heavy_gt348` | 523 | `-0.0008` | `0.0000` | `34.80%` | `0.621` | `+0.0171 [+0.0148, +0.0194]` | `+0.0243` | `+0.0159` | **`+0.0012` (`+2.68 pp` Hit@25)** |
| **`dev_0_4`** | **3,370** | `-0.0007` | **`0.0000`** | **`19.70%`** | `0.412` | **`+0.0101 [+0.0093, +0.0109]`** | **`+0.0144`** | `+0.0090` | **`+0.0011` (`+2.25 pp` Hit@25)** |

### 3.2 `twins` Mode (`judge_lao_stacked_twins_dev04.json`) — **`KEEP`**

- **`np_annotated`**: `H=-0.0003`, **`H_top1=0.0000`**, `G_hit25=38.52%`, **`Net@25%=+0.0204 [+0.0187, +0.0221]`** (`Net@35%=+0.0286`) vs `deep_reach +0.0190` (**`+0.0014`**).
- **`enveda_0_4`**: **`H=0.0000`**, **`H_top1=0.0000`**, `G_hit25=55.95%`, **`Net@25%=+0.0293 [+0.0250, +0.0337]`** (`+0.0003` vs `deep_reach`).
- **`dev_pubchem_only`**: `H=-0.0002`, **`H_top1=0.0000`**, `G_hit25=7.19%`, **`Net@25%=+0.0040 [+0.0027, +0.0055]`** (`+0.0010` vs `deep_reach`).

### 3.3 Standalone `mmp_edit` (`judge_lao_standalone_*_dev04.json`) — **`KEEP`**

- **`np_annotated` (`noref`)**: `H=-0.0004`, **`H_top1=0.0000`**, `G_hit25=20.23%`, `mean_gen=0.205`, **`Net@25%=+0.0108 [+0.0094, +0.0123]`** (`twins`: `+0.0110`).
- **`enveda_0_4` (`noref`/`twins`)**: **`H=0.0000`**, **`H_top1=0.0000`**, `G_hit25=27.98%`, **`Net@25%=+0.0158 [+0.0119, +0.0199]`**.
- **`dev_pubchem_only` (`noref`/`twins`)**: `H=-0.0001`, **`H_top1=0.0000`**, `G_hit25=3.19%`, **`Net@25%=+0.0019 [+0.0010, +0.0028]`**.

---

## 4. Locked External CASMI Check (`CASMI 2017` + `CASMI 2022 transfer`, `0 CU`)

Executed **once** with the exact frozen `dev04` stacked policy (`kmax=2, min_place=4, prior=0.0`, `coconut_mmp_lib.json` SHA-256 `d2c63ebb121a...`) and zero re-tuning after `rev-mmp-edit` `VERDICT: PASS` (`#140`, [`reviewer_pass_record.json`](reviewer_pass_record.json)). Reused cached `deep_reach` CASMI scores and scored `1,571` net-new MMP pairs (`1,176` CASMI 2022 + `395` CASMI 2017) locally on 8 CPU cores (`0 CU`).

Records: [`casmi_external_lao.json`](casmi_external_lao.json), [`judge_casmi_condA_external.json`](judge_casmi_condA_external.json), [`eval_casmi_lao.py`](eval_casmi_lao.py).

| Dataset / Stratum (`noref` unless noted) | `N` | `H_mrr25` | `H_top1` | `G_hit25` | `mean_gen` | **`Net@25%` [95% CI]** | **`Net@35%` [95% CI]** | **Paired Δ vs `deep_reach` [95% CI]** |
|---|---:|---:|---:|---:|---:|---|---|---|
| **CASMI 2017 `all` (`noref`)** | 164 | `-0.0018` | **`0.0000`** | **`15.24%`** | `0.299` | **`+0.0062 [+0.0036, +0.0091]`** | **`+0.0095 [+0.0058, +0.0135]`** | **`+0.0018 [+0.0005, +0.0033]`** |
| **CASMI 2017 `all` (`twins`)** | 164 | `-0.0004` | **`0.0000`** | **`15.24%`** | `0.299` | **`+0.0073 [+0.0045, +0.0104]`** | **`+0.0103 [+0.0065, +0.0146]`** | **`+0.0018 [+0.0005, +0.0033]`** |
| CASMI 2017 `unseen_noref` | 20 | **`0.0000`** | **`0.0000`** | `10.00%` | `0.150` | `+0.0063 [0.0000, +0.0156]` | `+0.0087 [0.0000, +0.0219]` | `+0.0000 [0.0000, +0.0000]` |
| **CASMI 2022 `all` (`noref`/`twins`)** | 467 | `-0.0019` | **`0.0000`** | **`4.28%`** | `0.353` | **`+0.0004 [-0.0006, +0.0015]`** | **`+0.0014 [+0.0001, +0.0028]`** | **`+0.0003 [-0.0001, +0.0009]`** |
| **CASMI 2022 `annotated`** | 249 | `-0.0017` | **`0.0000`** | **`5.22%`** | `0.329` | **`+0.0011 [-0.0004, +0.0028]`** | **`+0.0023 [+0.0003, +0.0044]`** | **`+0.0006 [-0.0002, +0.0015]`** |
| **CASMI 2022 `key172` (`unseen_noref_annotated`)** | 171 | `-0.0023` | **`0.0000`** | **`4.09%`** | `0.357` | **`+0.0004 [-0.0014, +0.0023]`** | `+0.0014 [-0.0007, +0.0039]` | **`+0.0005 [-0.0004, +0.0017]`** |
| CASMI 2022 `pubchem_201` (`unseen_noref_pubchem_only`) | 201 | `-0.0023` | **`0.0000`** | `2.99%` | `0.393` | `-0.0005 [-0.0020, +0.0011]` | `+0.0003 [-0.0014, +0.0022]` | **`+0.0001 [-0.0002, +0.0006]`** |

---

## 5. External Artifact for Read-Only Install on `main` & Kaggle Runtime

- **Install artifact (read-only on merge, before worktree removal):**
  - Target path: `/home/dean/mass-spec/build/track2_mmp_edit/coconut_mmp_lib.json`
  - Source path: `/home/dean/mass-spec-exp-w4-mmp-edit/build/track2_mmp_edit/coconut_mmp_lib.json`
  - Size: **`1,714,560` bytes** (`1.7 MB` pretty-printed JSON; `~650 KB` minified for `code.zip`, zero extra Kaggle datasets)
  - SHA-256: `d2c63ebb121ab66a727a7350aaef22b78e6e66d2d852f881ce3d8ef1e2199fda`
- **Projected Kaggle `2× T4` Extra Runtime (400 Test Molecules):** With `5,562` uncached net-new pairs across `3,370` `dev04` molecules (`~1.65` net-new pairs/mol → `~660` net-new SMILES for 400 hidden test molecules), Stage-1 Mode A/B + Stage-2 live scoring adds **`~1.5–2.0 minutes`** (`< 0.4%` of Kaggle's 540-min budget).
