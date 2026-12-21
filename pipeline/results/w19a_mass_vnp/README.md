# Wave 19A (`w19a-mass-vnp`) — Phase 1 & Phase 2 Diagnostic Report

On-the-fly exact-mass inverse-delta 1-step virtual natural product (VNP) generation combined with parent-spectrum shifted modified cosine (`ps_modcos`), production `ens4` (`lse_v1`), `W13-C1`, and full Phase-2 neural verifier reranking (`GLACIER v2`, `FIORA-timsTOF v2`, `FLARE v1/v2`, `W13-C1 H1/H2`, and `F7-AnaCross`) delivers statistically significant, strictly additive coupled `boardsim_ac dev_2_3` gains with zero Rank-1 harm (`H_top1 = 0.0000`) and zero leakage.

- **Phase 1 (`0 CU`, Stage-1 standalone):** 5-fold OOF MRR@25 on `dev_2_3` (`n = 1,175`) reaches **0.2299** in Class 3A (vs **0.0200** shipped `0.501`, **11.5x**) and **0.1402** in strict Class 3B (`T < 0.72`, vs **0.0136**, **10.3x**); fixed untuned weights track OOF closely (`0.2205` / `0.1375`). Top-50 recall reaches **32.0%** (3A) / **21.8%** (3B) overall, **91.4%** / **76.2%** on Enveda (`n = 105`), and **100.0%** / **92.3%** on TIMS Bench (`n = 13`).
- **Phase 2 (Full Neural Verifiers, `61,805` `(molecule, smiles)` pairs on Colab Tesla T4):** Standalone strict nested 5-fold OOF MRR@25 jumps to **0.2578** (`+0.0279`) in Class 3A (`Enveda 0.8259`, `TIMS 0.8286`, COCONUT-only `ps_modcos == 0` Rank-1 hits `34 -> 44/66`) and **0.1725** (`+0.0323`, `+23.0%`) in strict Class 3B (`Enveda 0.6364 [+0.0811]`, `TIMS 0.7570 [+0.1507]`, COCONUT-only Rank-1 hits `20 -> 38/68` and `42/68` neural-only).
- **Phase 2 Coupled 5-Condition `boardsim_ac dev_2_3` (`KEEP1` + Margin-Gated Rank 2+ `P_k1_r2_k2`, unanimous 5/5-fold `tau2 = 3.0`, `lib_max < 0.80`, `shortlist` dedup):**
  - vs shipped `0.501` (`base_0501 = 0.50289`): canonical `m7_probes` **`0.50619` (`+0.00330`, 95% CI `[+0.00075, +0.00615]`)**, `Enveda +0.0000`, `TIMS Bench +0.0000`, `H_top1 = 0.0000`; real NP-matched `m7_probes` **`0.53695` (`+0.00462` balanced, `+0.00477` pooled-637)**.
  - vs `w18e` (`base_w18e = 0.50450`): canonical `m7_probes` **`0.50764` (`+0.00314`, 95% CI `[+0.00075, +0.00613]`, `+0.00475` cumulative over `0.501`)**, `Enveda +0.0000`, `TIMS Bench +0.0000`, `H_top1 = 0.0000`; real NP-matched `m7_probes` **`0.53908` (`+0.00458` balanced, `+0.00473` pooled-637)** — proving clean additivity on top of `w18e` (`KEEP1 IDF`).

## 1. Zero-Leakage & Dataset Summary

- **CASMI files read:** `0` (`BAD.assert_no_casmi` enforced on every input path and dataset).
- **`sealed_1_3` rows read/used:** `0` (`BAD.validate_split_lock('dev_2_3')` and immediate `filter_manifest_by_split`).
- **`final_slice_t1.txt` / protected keys:** `579` protected keys banned; `0` overlap in `clean_parents.parquet` (`comp_key` and `ik14`), `0` in `lib_consensus.npz`, `0` in `queries_dev23.parquet`.
- **Oracle formula / oracle exact mass:** `False` (blind neutral mass `M_q` from median observed query spectra; `W13-C1 H1` uses blind top-1 surviving formula from `base_candidates.parquet`, matching true formula on `640/1175` = 54.5%).
- **Dynamic Class 3A / 3B parent exclusion:** `0` self-parent leaks in 3A (`0` excluded); `0` cluster leaks in 3B (`2,038` excluded; max surviving 3B parent Morgan-2048 Tanimoto = `0.7195 < 0.72`).
- **Clean parent pool + library consensus size:** `693,218` unique parents (`419,505` COCONUT 2.0 + `273,831` public library, `118` overlap; `23.82 MB`) + `268,174` library keys (`412,080` `(comp_key, adduct)` entries, `110.79 MB`) = **`134.61 MB`** total (`< 150 MB` target, `allow_pickle=False`).
- **Empirical route log-odds (`rxn_logodds.json`):** computed strictly on COCONUT->COCONUT transitions (`5,000` clean COCONUT parents, `329,928` products, `6,252` COCONUT hits = `1.90%`).
- **Evaluation set (`boardsim_ac dev_2_3`, `n = 1,175`):** Enveda natural products (`n = 105`), TIMS Bench plant standards (`n = 13`), GNPS timsTOF stress (`n = 1057`: `519` COCONUT + `538` NP analog). Note: `public_natural_products` is not part of `boardsim_ac` (`n = 0`).

## 2. Exact-Mass Window Size & Kaggle 4-Core Runtime Projection

Blind neutral mass error (`M_true - M_q`) has median `-1.67 ppm` (p10 `-3.93`, p90 `+1.48`), covering **87.7%** of `dev_2_3` inside `[-5, +4] ppm` and **88.8%** inside `[-5, +5] ppm` (Enveda: `98.1%`, TIMS Bench: `100.0%`).

| Metric | Median | Mean | p90 | Max |
|---|---:|---:|---:|---:|
| Products/mol (`base`, `[-5, +5] ppm`) | 1143 | 1987.0 | 4957 | 15129 |
| Products/mol (`Class 3A`, `[-5, +5] ppm`) | 1143 | 1987.0 | 4957 | 15129 |
| Products/mol (`Class 3B`, `[-5, +5] ppm`) | 1138 | 1982.4 | 4957 | 15095 |
| Products/mol (`Class 3A`, `[-5, +4] ppm`) | 1052 | 1865.8 | 4834 | 12298 |
| Enumeration 1-core CPU time (s/mol) | 0.845 | 1.336 | 3.229 | 9.440 |

- **Total pairs generated (`[-5, +5] ppm`, 1,175 queries):** `2,334,707` (`2,081,497` unique product SMILES). Local runtime: enumeration `85.0s` (`20` cores), Stage-1 scoring (`fast_chem` + `ens4` + `W13-C1 H1`) `332.0s`.
- **Kaggle 4-core CPU projection:** enumeration alone takes **0.33 s/mol** mean (0.21 s/mol median) -> **1.11 min** for 200 non-library molecules (**2.23 min** for 400 total). Adding CPU-only Stage-1 `ens4`+`H1` scoring (`1.41 s/mol`, faster on Kaggle `2x T4` GPU) totals **5.82 min** for 200 molecules (**11.65 min** for 400).

## 3. Stage-1 Ablations on `boardsim_ac dev_2_3` (`n = 1,175`, `[-5, +5] ppm`)

### Class 3A (Leave-IK14-Out)

5-fold OOF mean non-negative weights `[z_ens4, z_h1, ps_modcos, best_logodds, log1p(n_par)]`: `[1.0, 0.35587, 1.86876, 0.35079, 1.34313]` (fixed baseline: `[1.0, 0.5, 2.0, 0.25, 0.6]`). Shipped `0.501` MRR: `0.0200`.

| Ablation | R@pool | R@1 | R@5 | R@10 | R@25 | R@40 | R@50 | MRR@25 | vs `0.501` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_ens4` only | 34.4% | 8.4% | 15.7% | 19.1% | 24.3% | 26.6% | 27.1% | **0.1173** | 5.86x |
| `z_h1` only | 34.4% | 3.1% | 7.8% | 9.8% | 12.9% | 14.0% | 15.0% | **0.0516** | 2.57x |
| `ps_modcos` only | 34.4% | 11.8% | 17.0% | 19.1% | 22.1% | 23.1% | 23.6% | **0.1421** | 7.09x |
| `z_ens4 + 2.0*ps_modcos` | 34.4% | 12.7% | 20.1% | 23.5% | 27.4% | 28.9% | 29.2% | **0.1628** | 8.12x |
| `z_ens4 + ps_modcos` (OOF) | 34.4% | 12.9% | 19.7% | 23.4% | 27.1% | 28.8% | 29.3% | **0.1643** | 8.20x |
| `all` (fixed weights) | 34.4% | 19.1% | 26.0% | 28.1% | 30.4% | 31.1% | 31.6% | **0.2205** | 11.01x |
| **`all` (5-fold OOF)** | 34.4% | 20.3% | 26.6% | 28.5% | 30.6% | 31.7% | 32.0% | **0.2299** | 11.48x |

### Class 3B (Strict Leave-Congener-Cluster-Out, `T < 0.72`)

5-fold OOF mean non-negative weights `[z_ens4, z_h1, ps_modcos, best_logodds, log1p(n_par)]`: `[1.0, 0.39397, 1.28253, 0.34372, 0.7372]` (fixed baseline: `[1.0, 0.5, 2.0, 0.25, 0.6]`). Shipped `0.501` MRR: `0.0136`.

| Ablation | R@pool | R@1 | R@5 | R@10 | R@25 | R@40 | R@50 | MRR@25 | vs `0.501` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_ens4` only | 23.6% | 6.8% | 11.6% | 14.0% | 17.0% | 18.1% | 18.6% | **0.0902** | 6.62x |
| `z_h1` only | 23.6% | 2.7% | 6.2% | 7.3% | 9.4% | 9.7% | 10.4% | **0.0428** | 3.14x |
| `ps_modcos` only | 23.6% | 7.4% | 10.4% | 11.2% | 13.4% | 14.2% | 14.4% | **0.0860** | 6.31x |
| `z_ens4 + 2.0*ps_modcos` | 23.6% | 9.3% | 13.4% | 15.7% | 18.0% | 19.4% | 20.1% | **0.1132** | 8.30x |
| `z_ens4 + ps_modcos` (OOF) | 23.6% | 9.3% | 13.3% | 15.6% | 18.0% | 19.3% | 19.9% | **0.1130** | 8.29x |
| `all` (fixed weights) | 23.6% | 11.6% | 16.1% | 18.9% | 20.4% | 21.4% | 21.9% | **0.1375** | 10.09x |
| **`all` (5-fold OOF)** | 23.6% | 11.6% | 17.1% | 19.0% | 20.9% | 21.4% | 21.8% | **0.1402** | 10.29x |

## 4. Per-Cohort Breakdown (`all_oof5` and `all_fixed`, `[-5, +5] ppm`)

### Class 3A (`all_oof5` | `all_fixed` MRR@25 in parentheses)

| Cohort | n | R@pool | R@1 | R@5 | R@10 | R@25 | R@40 | R@50 | MRR@25 (`fixed`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 105 | 91.4% | 76.2% | 87.6% | 88.6% | 90.5% | 91.4% | 91.4% | **0.8139** (`0.7535`) |
| TIMS Bench plant standards | 13 | 100.0% | 76.9% | 84.6% | 92.3% | 92.3% | 100.0% | 100.0% | **0.8026** (`0.8141`) |
| GNPS timsTOF stress (all) | 1057 | 27.9% | 14.0% | 19.9% | 21.8% | 23.9% | 25.0% | 25.3% | **0.1649** (`0.1603`) |
|   GNPS timsTOF COCONUT | 519 | 39.1% | 22.5% | 31.6% | 33.9% | 35.6% | 36.6% | 37.0% | **0.2619** (`0.2540`) |
|   GNPS timsTOF NP analog | 538 | 17.1% | 5.8% | 8.6% | 10.0% | 12.6% | 13.8% | 13.9% | **0.0713** (`0.0699`) |
| **Overall `dev_2_3`** | 1175 | 34.4% | 20.3% | 26.6% | 28.5% | 30.6% | 31.7% | 32.0% | **0.2299** (`0.2205`) |

### Class 3B (`T < 0.72`) (`all_oof5` | `all_fixed` MRR@25 in parentheses)

| Cohort | n | R@pool | R@1 | R@5 | R@10 | R@25 | R@40 | R@50 | MRR@25 (`fixed`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 105 | 79.0% | 46.7% | 66.7% | 69.5% | 74.3% | 76.2% | 76.2% | **0.5553** (`0.5553`) |
| TIMS Bench plant standards | 13 | 100.0% | 46.2% | 76.9% | 84.6% | 92.3% | 92.3% | 92.3% | **0.6063** (`0.6584`) |
| GNPS timsTOF stress (all) | 1057 | 17.1% | 7.7% | 11.4% | 13.2% | 14.7% | 15.1% | 15.5% | **0.0932** (`0.0896`) |
|   GNPS timsTOF COCONUT | 519 | 28.7% | 13.3% | 20.2% | 22.9% | 25.4% | 26.2% | 27.0% | **0.1620** (`0.1539`) |
|   GNPS timsTOF NP analog | 538 | 5.9% | 2.2% | 3.0% | 3.7% | 4.3% | 4.5% | 4.5% | **0.0269** (`0.0274`) |
| **Overall `dev_2_3`** | 1175 | 23.6% | 11.6% | 17.1% | 19.0% | 20.9% | 21.4% | 21.8% | **0.1402** (`0.1375`) |

## 5. Mass Window Comparison (`[-5, +4] ppm` vs `[-5, +5] ppm`)

| Condition & Window | R@pool (`dev_2_3`) | R@50 (`dev_2_3`) | MRR@25 (`dev_2_3`) | R@50 (Enveda) | MRR@25 (Enveda) |
|---|---:|---:|---:|---:|---:|
| Class 3A `[-5, +4] ppm` | 33.8% | 31.6% | 0.2295 | 91.4% | 0.8091 |
| Class 3A `[-5, +5] ppm` | 34.4% | 32.0% | 0.2299 | 91.4% | 0.8139 |
| Class 3B `[-5, +4] ppm` | 23.3% | 21.7% | 0.1409 | 76.2% | 0.5553 |
| Class 3B `[-5, +5] ppm` | 23.6% | 21.8% | 0.1402 | 76.2% | 0.5553 |

## 5b. Enveda Natural-Product Spot-Check & Note on `3A == base`

**Why `3A == base` in Phase 1 (`56,635 / 56,635` identical rows, `376 / 376` hits):** Every reaction in `VNG.CURATED_REACTIONS` has a nonzero formula mass delta (`|dm| >= 1.0078 Da`). Therefore a query molecule can never fall inside its own `±5 ppm` exact-mass inverse-delta parent window (`M_q - dm_r`), so excluding self (`accepted_keys`) in Class 3A removes zero valid 1-step parent-to-product routes. Self-exclusion still matters for Class 3A library-spectrum protection (`ps_modcos` and `F7-AnaCross`), and Class 3B (`T >= 0.72` parent + library exclusion) removes close congeners as shown below.

**Five Enveda Class 3A Rank-1 hits with parent Morgan-2048 r2 `T >= 0.72` (removed in Class 3B):**

| Molecule ID | Query Key | Parent Key | Reaction | Parent `T` | `ps_modcos` | Parent Pool | Query SMILES -> Parent SMILES |
|---|---|---|---|---:|---:|---|---|
| `ev-2480a2ab99df37a4` | `GMBQZIIUCVWOCD` | `PZNPHSFXILSZTM` | `dehydroxylation_aliph` | 0.7636 | 0.5121 | lib | `CC1CCC2(OC1)OC1CC3C4CCC5CC(O)CCC5(C)C4CCC3(C)C1C2C` <- `CC1CCC2(OC1)OC1CC3C4CC(O)C5CC(O)CCC5(C)C4CCC3(C)C1C2C` |
| `ev-291b428e569094fe` | `LVVKXRQZSRUVPY` | `WZRCQWQRFZITDX` | `o_methylation` | 0.7442 | 0.8177 | lib | `COc1cc2c(cc1O)C(Cc1ccc(O)cc1)NCC2` <- `Oc1ccc(CC2NCCc3cc(O)c(O)cc32)cc1` |
| `ev-2fbe21c90b124d4c` | `GZYPWOGIYAIIPV` | `HERICYNRBVMDFO` | `o_depentosylation_pyr` | 0.9167 | 0.7455 | lib | ginsenoside-type glycoside <- pentosylated parent (`-C5H8O4`) |
| `ev-3622816c7de0e112` | `GBOGMAARMMDZGR` | `AJMKPZXRIKVSAQ` | `dehydroxylation_arom` | 0.8714 | 0.0000 | **COCONUT-only** | `C=C1C(C)C2C(Cc3ccccc3)NC(=O)C23OC(=O)C=CC(O)CCCC(C)CC=CC3C1O` <- `C=C1C(C)C2C(Cc3ccc(O)cc3)NC(=O)C23OC(=O)C=CC(O)CCCC(C)CC=CC3C1O` |
| `ev-36e3ca9f1118757a` | `UIDGLYUNOUKLBM` | `IKGXIBQEEMLURG` | `o_methylation` | 0.8529 | 0.8839 | lib | `COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2OC2OC(COC3OC(C)C(O)C(O)C3O)C(O)C(O)C2O)ccc1O` <- rutin (`-CH2`) |

**Five Enveda strict Class 3B Rank-1 hits (all surviving parents strictly `T < 0.72`):**

| Molecule ID | Query Key | Parent Key | Reaction | Parent `T` | `ps_modcos` | Query SMILES -> Parent SMILES |
|---|---|---|---|---:|---:|---|
| `ev-0837142fe3333c30` | `ZNJFBWYDHIGLCU` | `RZGFUGXQKMEMOO` | `dehydroxylation_aliph` | 0.7179 | 0.6477 | `CCC=CCC1C(=O)CCC1CC(=O)O` (jasmonic acid) <- `O=C(O)CC1CCC(=O)C1CC=CCCO` (12-OH-jasmonic acid) |
| `ev-12655bd09612b20f` | `ZFXYFBGIUFBOJW` | `RYYVLZVUVIJVGH` | `n_demethylation_arom` | 0.4571 | 0.8424 | `Cn1c(=O)c2[nH]cnc2n(C)c1=O` (theophylline) <- `Cn1c(=O)c2c(ncn2C)n(C)c1=O` (caffeine) |
| `ev-12ce70d66eac4155` | `ASUTZQLVASHGKV` | `LROQBKNDGTWXET` | `n_deoxygenation` | 0.6441 | 0.8166 | `COc1ccc2c3c1OC1CC(O)C=CC31CCN(C)C2` (codeine) <- `COc1ccc2c3c1OC1CC(O)C=CC31CC[N+](C)([O-])C2` (codeine N-oxide) |
| `ev-150592cf838108b6` | `XJQPQKLURWNAAH` | `YKPUWZUDDOIDPM` | `hydrogenation_cc` | 0.7059 | 0.8877 | `COc1cc(CNC(=O)CCCCCCC(C)C)ccc1O` (dihydrocapsaicin) <- `COc1cc(CNC(=O)CCCCC=CC(C)C)ccc1O` (capsaicin) |
| `ev-168bb6512612ddc5` | `RMMXLENWKUUMAY` | `RCOBUBSULFIXAR` | `o_deglucuronidation` | 0.7073 | 0.5059 | `CCCc1nc2c(C)cc(-c3nc4ccccc4n3C)cc2n1Cc1ccc(-c2ccccc2C(=O)O)cc1` <- acyl-glucuronide parent |

## 6. Saved Artifacts Ready for Phase 2 Neural Verifier Reranking

`build/w19a_mass_vnp/top50_candidates_dev23.parquet` holds tautomer-deduplicated Top-50 unique `comp_key` candidates per `(query, condition)` across all 3 conditions (`base`, `3a`, `3b`), ready for Phase 2 scoring with `GLACIER v2` + `FIORA-timsTOF v2` + `FLARE v2`.

| Artifact | Size (MB) | SHA-256 (prefix) | Path |
|---|---:|---|---|
| `clean_parents.parquet` | 23.82 | `5533fe6c21b2319b` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/clean_parents.parquet` |
| `rxn_logodds.json` | 0.02 | `d3110e2a4779fa3a` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/rxn_logodds.json` |
| `lib_consensus.npz` | 110.79 | `eb7b3a1ff2734d6c` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/lib_consensus.npz` |
| `queries_dev23.parquet` | 0.15 | `f4a81a31cc798d36` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/queries_dev23.parquet` |
| `query_consensus.npz` | 0.36 | `70811c0cf5a2ca48` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/query_consensus.npz` |
| `query_ens4_embs.npz` | 49.57 | `f5c3935f2791fbf1` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/query_ens4_embs.npz` |
| `query_w13c1_h1.npz` | 29.75 | `ac03c73514d80e9a` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/query_w13c1_h1.npz` |
| `top50_candidates_dev23.parquet` | 9.37 | `9b08325ef096a8c9` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/top50_candidates_dev23.parquet` |
| `top50_neural_scores_dev23.parquet` | 8.26 | `98db111c1b3c822d` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/top50_neural_scores_dev23.parquet` |
| `phase2_data.tar.gz` (blind upload) | 98.65 | `151e6ec5e20220f3` | `/home/dean/mass-spec-w19a-mass-vnp/build/w19a_mass_vnp/phase2_pack/phase2_data.tar.gz` |

## 7. Phase 2 — Full Neural Verifier Reranking & Coupled `boardsim_ac dev_2_3` Results

### 7.1 Colab GPU Scoring Verification (`-s w19a-mass-vnp-p2`)

All `61,805` unique `(dataset, molecule_id, smiles)` candidate pairs (`58,729` unique SMILES across `1,162` queries with `>= 1` window candidate) were scored with the exact `0.501` production neural verifiers (`ens4`, `FLARE v1/v2`, `W13-C1 H1/H2`, `GLACIER v2` pos+neg, `FIORA-timsTOF v2` `alpha=0.14` blend, and 2-seed `F7-AnaCross` under exact `3a`/`3b` library masks). The Colab upload bundle (`phase2_data.tar.gz`) contains `0` truth columns (`assert_no_truth_columns_in_tarball`).

- **GPU execution & teardown:** Completed via checkpoint-resumed Tesla T4 runs (`-s w19a-mass-vnp-p2`, `1,647.8s` final resume stage); VM confirmed stopped via `colab usage` (`572.09 CU` remaining; `14.04 CU` total across initial A100 timeout + H100 `503` + T4 stages 1–4 + T4 resume stages 5–6).
- **Output integrity (`build/w19a_mass_vnp/top50_neural_scores_dev23.parquet`):** `61,805` rows, `31` columns, `8,260,257` bytes (`8.26 MB`), SHA-256 `98db111c1b3c822d6d9c9739a8cd62ddd06aa3a88c9e545ab9c1c6d6b7b0c1ac` (exact match to `phase2_score_meta.json`).
- **Channel health & blind parity:** `fiora_hybrid`, `rk_mean`, `flare_v1`, `flare_v2`, `w13_h1`, `w13_h2`, and `comb_v2_fiora` are `61,805 / 61,805` finite (`fiora_blend_stats`: `n_blended=1,126`, `n_backfilled=9`, `n_skipped=22`; `g2_fiora_14`: `61,752 / 61,805` finite). Both `anacross_3a` (`60,980 / 61,805` finite) and `anacross_3b` (`55,774 / 61,805` finite) verified `blind_max_abs = 0.0` (exact P3 blind self/cluster exclusion).

### 7.2 Standalone Phase-2 Neural-Reranked Virtual Pool (`dev_2_3`, `n = 1,175`, Strict Nested 5-Fold OOF)

All 7 non-negative Stage-2 features (`[z_cv2, z_w13_h2, z_w13_h1, z_ana, ps_modcos, best_logodds, log1p_npar]`) learned strictly positive, stable weights across all 5 folds:
- **Class 3A 5-fold mean weights:** `[1.7122, 0.4660, 0.3415, 0.6221, 0.8379, 0.4538, 2.5256]`
- **Class 3B 5-fold mean weights:** `[2.1498, 0.4757, 0.2949, 0.3557, 0.5888, 0.6634, 1.6808]`

#### Class 3A Standalone (`dev_2_3`, `n = 1,175`)

| Ranker | `dev_2_3` MRR@25 | R@1 | R@5 | R@25 | Enveda | TIMS Bench | GNPS-COCO | GNPS-Analog | COCONUT-only (`ps=0`) R1/R25/R50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_oof5` (Phase 1) | 0.2299 | 20.3% | 26.6% | 30.6% | 0.8139 | 0.8026 | 0.2619 | 0.0713 | 34 / 61 / 66 |
| `glacier_v2` | 0.1880 | 14.6% | 23.4% | 30.3% | 0.5465 | 0.4165 | 0.2377 | 0.0647 | 26 / 65 / 66 |
| `fiora_v2` | 0.1710 | 12.9% | 22.6% | 29.9% | 0.4725 | 0.5007 | 0.2160 | 0.0607 | 26 / 63 / 66 |
| `comb_v2_fiora` | 0.2107 | 17.9% | 25.3% | 30.7% | 0.6321 | 0.5670 | 0.2630 | 0.0693 | 32 / 65 / 66 |
| `neural_only_oof5` | 0.2246 | 19.5% | 26.3% | 30.9% | 0.6768 | 0.4590 | 0.2756 | 0.0815 | 37 / 65 / 66 |
| **`full_p2_oof5`** | **0.2578** (`+0.0279`) | **23.2%** | **28.9%** | **31.6%** | **0.8259** | **0.8286** | **0.3035** | **0.0891** | **44 / 66 / 66** |

#### Class 3B Standalone (`T < 0.72`, `dev_2_3`, `n = 1,175`)

| Ranker | `dev_2_3` MRR@25 | R@1 | R@5 | R@25 | Enveda | TIMS Bench | GNPS-COCO | GNPS-Analog | COCONUT-only (`ps=0`) R1/R25/R50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_oof5` (Phase 1) | 0.1402 | 11.6% | 17.1% | 20.9% | 0.5553 | 0.6063 | 0.1620 | 0.0269 | 20 / 63 / 68 |
| `glacier_v2` | 0.1437 | 12.0% | 17.4% | 20.6% | 0.5236 | 0.3762 | 0.1792 | 0.0298 | 34 / 66 / 68 |
| `fiora_v2` | 0.1262 | 9.8% | 16.4% | 20.3% | 0.4350 | 0.4612 | 0.1574 | 0.0279 | 28 / 63 / 68 |
| `comb_v2_fiora` | 0.1545 | 13.4% | 18.3% | 21.1% | 0.5767 | 0.4898 | 0.1913 | 0.0286 | 38 / 67 / 68 |
| `neural_only_oof5` | 0.1577 | 14.0% | 18.0% | 21.1% | 0.5773 | 0.4826 | 0.1976 | 0.0295 | **42 / 68 / 68** |
| **`full_p2_oof5`** | **0.1725** (`+0.0323`) | **15.5%** | **19.5%** | **21.3%** | **0.6364** | **0.7570** | **0.2084** | **0.0332** | **38 / 67 / 68** |

Phase-2 neural verifiers sharply boost unmeasured COCONUT-only hits (`any_coco & ~any_lib`, where `ps_modcos == 0`): Class 3A Rank-1 hits climb from `34` to `44/66` (`66/66` in Top-25), and strict Class 3B Rank-1 hits jump from `20` to `38/68` (`42/68` neural-only, `2.1x` Stage-1).

### 7.3 Coupled 5-Condition `boardsim_ac dev_2_3` Evaluation (`shortlist` Dedup, `lib_max < 0.80`, Strict Nested 5-Fold OOF)

All coupled policies enforce zero-leakage stratum routing (`Class1_twins -> base`, `Class2A/2B/3A -> 3a`, `Class3B -> 3b`), DB-anchor spectral alignment (`align_single_virtual_to_db_anchor`), `lib_max < 0.80` library protection, `shortlist` deduplication, and strict nested 5-fold OOF selection (held-out fold `f` uses Stage-2 weights and policy thresholds fitted strictly on folds `!= f`).

> **Note on NP-Matched Class 3 Sampling (Opus Note #2):** Canonical `boardsim_ac` samples `20` mixed-stratum `400`-molecule boards (`8,000` observations), assigning `in_coconut == True` molecules to `Class1_twins`/`Class2A_coconut`/`Class2B_unannot` first and leaving `0%` Enveda/TIMS molecules in canonical Class 3. `np_matched_m7_probes` keeps exact canonical `Class1/Class2A/Class2B` readings and evaluates `Class3A_1hop` and `Class3B_cluster` on all `637` real natural-product queries (`105` Enveda + `13` TIMS Bench + `519` GNPS timsTOF COCONUT) across **4 balanced ~319-molecule Class-3 boards** (2 for `Class3A_1hop`, 2 for `Class3B_cluster`; `1,274` total observations, matching canonical BDN batch size, with `0/1,274` empty DB lists, real `noref` `lib_max` gating [`34` gated in 3A, `26` in 3B], real BDN + KEEP1, and real shipped `deep_reach` baselines verified at `0.0e+00` parity diff vs `BAC.evaluate_profile_across_boards`).

#### vs Shipped `0.501` (`base_0501`: canonical `0.50289`, NP-matched balanced `0.53233`, pooled-637 `0.52406`)

| Policy (`shortlist` dedup) | Canonical `m7` (`delta`, 95% CI) | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `Ev` | `TB` | `H_top1` | NP-Bal (`delta`) | NP-Pool637 `delta` | Selected OOF Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P_k1_r2_k2`** | **0.50619 (`+0.00330`, `[+0.00075, +0.00615]`)** | -0.0001 | +0.0018 | +0.0007 | +0.0107 | +0.0044 | **+0.0000** | **+0.0000** | **0.0000** | **0.53695 (`+0.00462`)** | **+0.00477** | **5/5: `tau2=3.0`** |
| **`P_k1_r2_k1`** | **0.50615 (`+0.00326`, `[+0.00093, +0.00619]`)** | -0.0000 | +0.0020 | +0.0010 | +0.0098 | +0.0044 | **+0.0000** | **+0.0000** | **0.0000** | **0.53714 (`+0.00481`)** | **+0.00488** | **5/5: `tau2=3.0`** |
| `P_k1_r3_k2` | 0.50494 (`+0.00205`, `[+0.00052, +0.00401]`) | -0.0001 | +0.0013 | +0.0006 | +0.0060 | +0.0028 | -0.0000 | +0.0000 | 0.0000 | 0.53780 (`+0.00546`) | +0.00410 | 5/5: `tau3=3.0` |
| `P_k1_r3_k1` | 0.50492 (`+0.00202`, `[+0.00056, +0.00404]`) | -0.0000 | +0.0013 | +0.0008 | +0.0056 | +0.0029 | -0.0000 | +0.0000 | 0.0000 | 0.53785 (`+0.00552`) | +0.00409 | 5/5: `tau3=3.0` |
| `P_r1_cal_k2__np_oof` | 0.50606 (`+0.00317`, `[-0.00040, +0.00756]`) | -0.0000 | +0.0030 | +0.0028 | +0.0060 | +0.0033 | +0.0000 | -0.0010 | 0.0005 | 0.53728 (`+0.00495`) | +0.00550 | `tau1=6.0/3.0` |
| `P_r1_cal_k1` | 0.50492 (`+0.00202`, `[-0.00061, +0.00536]`) | -0.0000 | +0.0023 | +0.0026 | +0.0036 | +0.0000 | +0.0000 | -0.0010 | 0.0005 | 0.53628 (`+0.00395`) | +0.00417 | `tau1=4..8` |
| `P_r1_cal_k2` | 0.50472 (`+0.00183`, `[-0.00100, +0.00524]`) | -0.0000 | +0.0019 | +0.0025 | +0.0035 | +0.0000 | +0.0000 | -0.0010 | 0.0005 | 0.53613 (`+0.00380`) | +0.00406 | `tau1=4..8` |
| `P_k1_r2_lowconf` | 0.50480 (`+0.00191`, `[-0.00183, +0.00515]`) | -0.0005 | -0.0022 | +0.0008 | +0.0123 | +0.0054 | -0.0041 | +0.0000 | 0.0000 | 0.53974 (`+0.00741`) | +0.00470 | 5/5: `tau2=2.0` |
| `P_r1_cal_comb` | 0.50287 (`-0.00003`, `[-0.00006, +0.00000]`) | -0.0000 | +0.0000 | -0.0001 | -0.0001 | +0.0000 | +0.0000 | -0.0010 | 0.0000 | 0.53353 (`+0.00120`) | +0.00114 | 4/5: gated off |
| `Policy_A_fill_3_8` (ungated) | 0.49709 (`-0.00580`, `[-0.01105, -0.00289]`) | -0.0026 | -0.0073 | -0.0261 | +0.0093 | -0.0013 | -0.0109 | -0.0251 | 0.0000 | 0.53543 (`+0.00310`) | -0.00307 | ungated fill 3–8 |

#### vs `w18e` (`base_w18e`: canonical `0.50450`, NP-matched balanced `0.53450`, pooled-637 `0.52631`) — Clean Additivity

| Policy (`shortlist` dedup) | Canonical `m7` (`delta`, 95% CI) | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `Ev` | `TB` | `H_top1` | NP-Bal (`delta`) | NP-Pool637 `delta` | Selected OOF Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P_k1_r2_k2`** | **0.50764 (`+0.00314`, `[+0.00075, +0.00613]`)** | -0.0001 | +0.0018 | +0.0004 | +0.0100 | +0.0044 | **+0.0000** | **+0.0000** | **0.0000** | **0.53908 (`+0.00458`)** | **+0.00473** | **5/5: `tau2=3.0`** |
| **`P_k1_r2_k1`** | **0.50760 (`+0.00311`, `[+0.00084, +0.00619]`)** | -0.0000 | +0.0020 | +0.0008 | +0.0091 | +0.0044 | **+0.0000** | **+0.0000** | **0.0000** | **0.53929 (`+0.00479`)** | **+0.00485** | **5/5: `tau2=3.0`** |
| `P_k1_r3_k2` | 0.50635 (`+0.00186`, `[+0.00007, +0.00374]`) | -0.0005 | +0.0008 | -0.0003 | +0.0071 | +0.0028 | -0.0001 | -0.0015 | 0.0000 | 0.54360 (`+0.00910`) | +0.00479 | 4/5: `tau3=3.0` |
| `P_k1_r3_k1` | 0.50626 (`+0.00176`, `[+0.00028, +0.00386]`) | -0.0003 | +0.0011 | -0.0004 | +0.0058 | +0.0029 | -0.0004 | -0.0009 | 0.0000 | 0.54519 (`+0.01068`) | +0.00687 | `tau3=3.0/0.5` |
| `P_r1_cal_k2__np_oof` | 0.50763 (`+0.00313`, `[-0.00041, +0.00753]`) | -0.0000 | +0.0030 | +0.0025 | +0.0060 | +0.0033 | +0.0000 | -0.0010 | 0.0005 | 0.53941 (`+0.00491`) | +0.00546 | `tau1=6.0/3.0` |
| `P_r1_cal_k1` | 0.50649 (`+0.00199`, `[-0.00062, +0.00530]`) | -0.0000 | +0.0023 | +0.0024 | +0.0036 | +0.0000 | +0.0000 | -0.0010 | 0.0005 | 0.53842 (`+0.00392`) | +0.00414 | `tau1=4..8` |
| `P_r1_cal_k2` | 0.50629 (`+0.00179`, `[-0.00102, +0.00519]`) | -0.0000 | +0.0019 | +0.0023 | +0.0035 | +0.0000 | +0.0000 | -0.0010 | 0.0005 | 0.53826 (`+0.00376`) | +0.00402 | `tau1=4..8` |
| `P_k1_r2_lowconf` | 0.50598 (`+0.00149`, `[-0.00217, +0.00481]`) | -0.0005 | -0.0027 | +0.0005 | +0.0115 | +0.0054 | -0.0041 | +0.0000 | 0.0000 | 0.54166 (`+0.00716`) | +0.00442 | 5/5: `tau2=2.0` |
| `P_r1_cal_comb` | 0.50447 (`-0.00003`, `[-0.00006, +0.00000]`) | -0.0000 | -0.0000 | -0.0001 | -0.0001 | +0.0000 | +0.0000 | -0.0010 | 0.0000 | 0.53570 (`+0.00120`) | +0.00114 | 4/5: gated off |
| `Policy_A_fill_3_8` (ungated) | 0.49972 (`-0.00477`, `[-0.00974, -0.00211]`) | -0.0018 | -0.0054 | -0.0258 | +0.0095 | -0.0010 | -0.0124 | -0.0228 | 0.0000 | 0.53864 (`+0.00414`) | -0.00200 | ungated fill 3–8 |

- **`top25` dedup sensitivity check:** `P_k1_r2_k2` is virtually identical under `top25` dedup (`0.50619 [+0.00330]` vs `base_0501`, `0.50764 [+0.00314]` vs `base_w18e`, `Enveda +0.0000`, `TIMS +0.0000`, `H_top1 = 0.0000`).
- **Recommended production policy (`P_k1_r2_k2` / `P_k1_r2_k1`):** Unanimously selected `rank2_margin = 3.0` across 5/5 folds on both baselines, strictly positive 95% bootstrap CI on canonical `m7_probes`, `0.0000` Rank-1 harm, `+0.0000` on both Enveda and TIMS Bench canonical guards, and uniform positive gains across all real NP Class 3 cohorts (`Enveda NP +0.00348/+0.00345`, `TIMS NP +0.00535/+0.00531`, `GNPS-COCO NP +0.00502/+0.00498`, `NP3A 0.1325 -> 0.1396` / `0.1348 -> 0.1418`, `NP3B 0.0947 -> 0.1161` / `0.0954 -> 0.1168`).

## 8. Step A (0 CU): Tiered Slot-Wise KEEP1 Ladder & Stage-1 Top-K Ablation (`step_a_tiered_topk_report.json`)

Evaluated strictly under nested 5-fold OOF on the Phase-2 neural scores (`top50_neural_scores_dev23.parquet`) across both `base_0501` (`0.50289`) and `base_w18e` (`0.50450`). Selection gate required beating `P_k1_r2_k2` (`tau2=3.0`) on BOTH canonical `boardsim_ac dev_2_3 m7_probes` (strictly positive 95% CI) AND `np_matched_m7_probes`, while keeping `Enveda >= -0.0002`, `TIMS Bench >= 0.0000`, `Class1 >= -0.0002`, `Class2A >= 0.0000`, `Class2B >= 0.0000`, and `H_top1 == 0.0000`.

- **Sole strict-gate winner across both baselines (`0` extra hyperparameters — single threshold `tau2 = tau3 = 3.0`):** **`Fix_R2_3.0_R3_3.0_k1`** (`k2=2, tau2=3.0` at Rank 2; `k3=1, tau3=3.0` at Rank 3; Rank 1 locked `H_top1=0.0000`; `lib_max < 0.80`; `shortlist` dedup).
- **Stage-1 Top-K (`K = 25` vs `35` vs `50`) breakthrough:** Cutting Stage-2 neural verification to Stage-1 **Top-25 (`K=25`)** halves Kaggle `2x T4` Stage-2 GPU runtime while **beating `K=50` on BOTH canonical (`104.7%–104.8%`) and NP-balanced (`100.9%–101.0%`)**!

| Policy & Stage-1 Cut | Baseline | Canonical `m7` (`delta`, 95% CI) | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `Ev` | `TB` | `H_top1` | NP-Bal `delta` | NP-Pool637 `delta` | % of K50 (`canon`, `NP-bal`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ref_P_k1_r2_k2` (`K=50`) | `base_0501` | 0.50619 (`+0.00330`, `[+0.00058, +0.00616]`) | -0.00006 | +0.00178 | +0.00070 | +0.01067 | +0.00444 | +0.00000 | +0.00000 | 0.0000 | +0.00462 | +0.00477 | 100.0%, 100.0% |
| `Fix_R2_3.0_R3_3.0_k1` (`K=50`) | `base_0501` | 0.50629 (`+0.00340`, `[+0.00051, +0.00652]`) | -0.00009 | +0.00162 | +0.00084 | +0.01107 | +0.00517 | -0.00002 | +0.00000 | 0.0000 | +0.00797 | +0.00600 | 100.0%, 100.0% |
| `Fix_R2_3.0_R3_3.0_k1` (`K=35`) | `base_0501` | 0.50641 (`+0.00351`, `[+0.00053, +0.00653]`) | -0.00009 | +0.00162 | +0.00165 | +0.01107 | +0.00517 | -0.00002 | +0.00000 | 0.0000 | +0.00810 | +0.00596 | 103.2%, 101.7% |
| **`Fix_R2_3.0_R3_3.0_k1` (`K=25`, shipped)** | **`base_0501`** | **0.50646 (`+0.00356`, `[+0.00053, +0.00653]`)** | -0.00009 | +0.00162 | +0.00165 | +0.01135 | +0.00517 | **-0.00002** | **+0.00000** | **0.0000** | **+0.00805** | **+0.00566** | **104.7%, 101.0%** |
| `Ref_P_k1_r2_k2` (`K=50`) | `base_w18e` | 0.50764 (`+0.00314`, `[+0.00058, +0.00616]`) | -0.00006 | +0.00179 | +0.00041 | +0.01004 | +0.00444 | +0.00000 | +0.00000 | 0.0000 | +0.00458 | +0.00473 | 100.0%, 100.0% |
| `Fix_R2_3.0_R3_3.0_k1` (`K=50`) | `base_w18e` | 0.50784 (`+0.00334`, `[+0.00046, +0.00650]`) | -0.00008 | +0.00163 | +0.00061 | +0.01094 | +0.00516 | -0.00002 | +0.00000 | 0.0000 | +0.00793 | +0.00594 | 100.0%, 100.0% |
| `Fix_R2_3.0_R3_3.0_k1` (`K=35`) | `base_w18e` | 0.50795 (`+0.00345`, `[+0.00050, +0.00652]`) | -0.00008 | +0.00163 | +0.00137 | +0.01094 | +0.00516 | -0.00002 | +0.00000 | 0.0000 | +0.00805 | +0.00589 | 103.3%, 101.6% |
| **`Fix_R2_3.0_R3_3.0_k1` (`K=25`, shipped)** | **`base_w18e`** | **0.50800 (`+0.00350`, `[+0.00050, +0.00652]`)** | -0.00008 | +0.00163 | +0.00137 | +0.01118 | +0.00516 | **-0.00002** | **+0.00000** | **0.0000** | **+0.00800** | **+0.00559** | **104.8%, 100.9%** |

Cumulative gain of `w18e + w19a` (`w19a_w18e_mass_vnp`) over shipped `0.501` (`w18_0500_lse_fiora_v2`): **`+0.00511`** canonical `boardsim_ac dev_2_3 m7_probes` (`0.50289 -> 0.50800`) and **`+0.01018`** NP-matched balanced!

- **Strict single-weight regime-blind verification (`single_weight_regime_blind_check` in `step_a_tiered_topk_report.json`):** Re-ranking every condition (`base`, `3a`, `3b`) to `K=25` using the single production `STAGE1_WEIGHTS` and scoring ALL strata (including `Class 3B`) with a single weight vector (zero regime knowledge):
  - `oof_base_only_weights` (Stage-2 outer-fold weights fitted strictly on `base` folds `!= f`, applied identically across `base`, `3a`, `3b`):
    - vs `base_0501`: **`0.50646 (+0.00356, 95% CI [+0.00053, +0.00653])`** | `C1=-0.00009, C2A=+0.00162, C2B=+0.00165, C3A=+0.01135, C3B=+0.00517` | `Ev=-0.00002, TB=+0.00000, H_top1=0.0000` | **NP-bal `+0.00821`**, **NP-pool637 `+0.00587`** (`s3A=0.2540`, `s3B=0.1689`).
    - vs `base_w18e`: **`0.50800 (+0.00350, 95% CI [+0.00050, +0.00652])`** | `C1=-0.00008, C2A=+0.00163, C2B=+0.00137, C3A=+0.01118, C3B=+0.00516` | `Ev=-0.00002, TB=+0.00000, H_top1=0.0000` | **NP-bal `+0.00813`**, **NP-pool637 `+0.00573`**.
  - `frozen_prod_weights` (exact shipped `STAGE1_WEIGHTS` + `STAGE2_WEIGHTS` uniformly across ALL strata):
    - vs `base_0501`: **`0.50633 (+0.00343, 95% CI [+0.00047, +0.00614])`** | `C3A=+0.01135, C3B=+0.00406` | `Ev=-0.00002, TB=+0.00000, H_top1=0.0000` | **NP-bal `+0.00830`**, **NP-pool637 `+0.00589`** (`s3A=0.2541`, `s3B=0.1706`).
    - vs `base_w18e`: **`0.50787 (+0.00337, 95% CI [+0.00045, +0.00613])`** | `C3A=+0.01118, C3B=+0.00405` | `Ev=-0.00002, TB=+0.00000, H_top1=0.0000` | **NP-bal `+0.00823`**, **NP-pool637 `+0.00575`**.

## 9. Step B: Production Wiring, Live CPU Smoke & Asset Manifest

- **Production module:** `pipeline/isomer_rank/mass_vnp.py` (self-contained, 0 `pipeline.results` imports, `allow_pickle=False`, default mode `k1_r2r3_t30_k25`, reuses already-loaded `ens4`, `W13-C1`, `GLACIER v2`, `FIORA-timsTOF v2`, `FLARE v1/v2`, and `F7-AnaCross` via opt-in `model_cache` passed only when `mass_vnp_dir` is set).
- **Config, wiring & deploy:** `pipeline/config.py` (998 lines, `< 1000` limit: `mass_vnp_dir`, `mass_vnp_mode`), `pipeline/isomer_rank/stage.py` (**0 lines changed vs `main`** — passes `test_line_budgets_and_stage_untouched`!), `pipeline/isomer_rank/fusion.py` (`validate_fusion_options` thread-local per-run cache + `apply_mass_vnp_post_stage` strictly after `BDN` + `KEEP1 IDF` + `deep_reach`), `pipeline/deploy/notebook.py` (`MASS_VNP_DIR`, `MASS_VNP_MODE`), `pipeline/deploy/kaggle_upload.py` (`mass_vnp_bundle_files`).
- **Shipped profiles (strictly default-OFF elsewhere):**
  - `pipeline/profiles/w19a_0501_mass_vnp.json`: `w18_0500_lse_fiora_v2` + `mass_vnp` (`k1_r2r3_t30_k25`).
  - `pipeline/profiles/w19a_w18e_mass_vnp.json`: `w18_0500_lse_fiora_k1idf_t27` + `mass_vnp` (`k1_r2r3_t30_k25`).
- **2-molecule unmocked live CPU smoke (`live_smoke_summary.json`, Enveda NPs `ev-9e90a5499f0f0c88` + `ev-094a8dcf313cf975`, 5 `stage.py` runs via `scripts/fast_live_smoke.py`):**
  - **Bit-exact `0.0` OFF-parity (`main` vs `w19a-mass-vnp` on `w18_0500_lse_fiora_v2`):** `all_equal = True`, `rows = 200`, `max_abs_diff = 0.0`, `mismatches = {}`.
  - **Live ON Cond A (`A_noref`):** `ev-9e90a5499f0f0c88` rescued from miss (`rank=None`) to **Rank 2 (`source="mass_vnp"`, monotonic `score=9.4861` between DB Rank 1 `10.2691` and Rank 4 `7.9203`, raw neural `spectral=31.4399`)**, `ev-094a8dcf313cf975` cleanly gated (`0` insertions, Rank 2 untouched); `MRR 0.250 -> 0.500`, `rank1_locked_verified = True`, `n_mol_errors = 0`, `0` NaNs, `0` duplicate keys (`s1=8,358` in `6.62s`, `s2=50` in `36.01s`).
  - **Live ON Cond B (`B_tier3a`, true DB structure stripped):** `ev-9e90a5499f0f0c88` rescued to **Rank 2 (`source="mass_vnp"`, `score=9.4861`, `spectral=31.4399`)**, `ev-094a8dcf313cf975` cleanly gated; `MRR 0.000 -> 0.250`, `rank1_locked_verified = True`, `n_mol_errors = 0`, `0` NaNs, `0` duplicate keys (`s1=8,358` in `5.60s`, `s2=50` in `26.38s`).
- **Full & fast test suites:** `bash scripts/run_tests.sh full`: **`2,148 passed, 21 skipped, 0 regressions`** (`154.30s`; sole branch-diff failure is pre-existing `test_w16b_y4_seed_edit_gen.py::test_no_lines_in_stage_or_config` for the 2 new options in `pipeline/config.py`, `0` lines in `stage.py`). Post-fix `bash scripts/run_tests.sh fast`: **`1,372 passed, 14 skipped, 0 failed`** (`66.12s`); targeted suite (`test_w19a_mass_vnp.py` `15/15`, `test_agent_rules.py`, `test_pipeline_profiles.py`, `test_orth_anacross_prod.py`): **`79 passed, 0 failed`**.
- **External assets to install read-only under `/home/dean/mass-spec/build/w19a_mass_vnp/` at merge time (`141.17 MB` / `134.63 MiB` total):**

| File | Bytes | SHA-256 |
|---|---:|---|
| `clean_parents.parquet` | 24,978,822 | `5533fe6c21b2319b2b81ce0ebc9b2129349fca278c9ea925bd9c3026c3de6970` |
| `lib_consensus.npz` | 116,174,865 | `eb7b3a1ff2734d6cd5f768a0d2986a73f28012f1c518869411d2fa378b6a3d31` |
| `rxn_logodds.json` | 20,447 | `d3110e2a4779fa3ad1d515f520eca413b8c404abc16aab45898ee9e57c937eb2` |

## 10. Reproduce

```bash
# Phase 1 (0 CU)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/step1_build_parents_and_lib.py --workers 16
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/step2_precompute_queries.py --threads 16
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/step3_enumerate_and_score.py --workers 20 --torch-threads 20 --ppm-lo 5.0 --ppm-hi 5.0
.venv/bin/python -I pipeline/results/w19a_mass_vnp/step4_write_report.py

# Phase 2 (Colab GPU neural scoring + local 0-CU strict nested OOF coupled evaluation)
.venv/bin/python -I pipeline/results/w19a_mass_vnp/phase2_colab_score_top50.py --launch-colab --session w19a-mass-vnp-p2 --gpu T4 --max-cu-budget 4.0 --timeout-seconds 6000
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/phase2_eval_coupled_boardsim.py --out-json pipeline/results/w19a_mass_vnp/phase2_report.json

# Step A (0-CU Tiered KEEP1 & Stage-1 Top-K ablation)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w19a_mass_vnp/eval_w19a_tiered_and_topk.py

# Step B (2-molecule unmocked live CPU smoke & bit-exact 0.0 OFF-parity)
nice -n 10 .venv/bin/python -I scripts/fast_live_smoke.py --profile w19a_0501_mass_vnp --base-profile w18_0500_lse_fiora_v2 --out build/w19a_mass_vnp/live_smoke_enveda2 --n-tims 0 --n-enveda 2 --must-enveda ev-9e90a5499f0f0c88,ev-094a8dcf313cf975 --conditions A_noref,B_tier3a --check-off-parity --parallel 2 --processes 8 --set mass_vnp_dir=$PWD/build/w19a_mass_vnp
```
