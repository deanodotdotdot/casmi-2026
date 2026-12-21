# Experiment 2 (`Ranker-v2`): Multi-Polarity Hard-Negative Ranker on L4

## Summary & Verdict

**Verdict: GO for Arm A (`ranker_v2_mp50_35_15`) in the locked 3-way ensemble `ens3_v2A = mean(v2_A, sim67, final30B)`.**

Experiment 2 combines three validated upgrades into a single 30-epoch `PairModel` ranker that remains 100% state-dict and inference compatible with `pipeline/isomer_rank/model.py` (`strict=True`, `106,125,255` parameters):

1. **Fast L4 trainer (`fast_path=True`, numerically verified parity):** Trained each 30-epoch model (`43,920` steps) in **5.47–5.49 hours** on a single Colab `L4` GPU (`1.60×` end-to-end speedup vs `Exp 2b`'s `8.80 h`; `31.61 CU` total across both parallel arms; `0.999977` mean cosine vs strict FP32 on `ssl_model.ckpt` using strict FP32 elementwise Fourier phases + BF16 `ff_fourier` linear layers + TF32; see [L4_OPTIMIZATION.md](L4_OPTIMIZATION.md)).
2. **Multi-polarity leak-free simulated factory (`Exp 2a`):** `9,771,316` simulated timsTOF spectra across `814,983` annotated structures covering `[M+H]+` (`s3_arm3`), `[M-H]-` (`s2_neg`), and `[M+CH2O2-H]-` (`s2_neg` formate). Zero overlap with library, evaluation, CASMI, or holdout molecules.
3. **Exact same-formula constitutional isomer hard negatives (`Exp 2b` winning recipe):** `NEGATIVES ONLY` (`3,662,774` zero-leakage rows, `0` leakage keys, `0` IK14 overlap, `0` self-hits, `99.04%` training molecules matched), `curriculum_final_share=0.25`, `k_negatives=16`, `exact_pubchem_share=0.5`, `negative_library_share=0.5`, `curriculum_lr_restart=0.3`, and `intensity_transform="linear"`.

**Why Arm A (`50:35:15` including `[M+CH2O2-H]-` formate) beat Arm B (`60:40` without formate):**
On the pooled development folds 0–4 (`3,402` unseen molecules), `ens3_v2A` beat `ens3_v2B` with a statistically significant paired gain across all three evaluation tiers:
- **Ranker-alone (`3,402` unseen):** `+0.0060 [+0.0013, +0.0108]` (`0.3523` vs `0.3463`).
- **Full `0.425` pipeline (`3,402` unseen):** `+0.0034 [+0.0002, +0.0065]` (`0.6454` vs `0.6420`).
- **Wave 1 Mega-Stack (`3,402` unseen):** `+0.0031 [+0.0001, +0.0062]` (`nolib`) and `+0.0023 [+0.0002, +0.0045]` (`S5_tw`).

**Headline gains of locked winner `ens3_v2A` (fixed `0.425` weights, zero refitting):**
- **Development folds 0–4 (`3,402` unseen):**
  - Ranker-alone: `0.3523` (**`+0.0251 [+0.0189, +0.0314]`** vs `base3`, **`+0.0157 [+0.0095, +0.0218]`** vs `t2_ens`). On natural products (`1,055` unseen): `0.3840` (**`+0.0429 [+0.0314, +0.0546]`** vs `base3`, **`+0.0267 [+0.0154, +0.0384]`** vs `t2_ens`); on `neg-spec-only` (`740` unseen): solo `v2_A` gains **`+0.0740 [+0.0524, +0.0956]`** over `sim67_timstof`.
  - Full `0.425` pipeline: `0.6454` (**`+0.0087 [+0.0046, +0.0129]`** vs `baseline_0425`, `+0.0042` vs `t2_ens`, `+0.0058` vs `e2b_iso`). On natural products (`1,055` unseen): `0.6906` (**`+0.0107 [+0.0027, +0.0187]`** vs `0.425`, `+0.0051` vs `t2_ens`, **`+0.0103 [+0.0023, +0.0182]`** vs `e2b_iso`; `neg_only +0.0297 [+0.0049, +0.0565]` vs `e2b_iso`).
  - Stacked on Wave 1 Champion (`s3_arm3` pos + `s2_neg` neg + `fmax_ent` lib): `0.6620` (`+0.0253 [+0.0188, +0.0319]` vs `0.425`, **`+0.0017 [-0.0021, +0.0055]`** over Wave 1 Champion `0.6603`; `S5_tw +0.0025 [-0.0002, +0.0051]` over Wave 1 Champion; `Enveda 171 = 0.8788`, `+0.0369 [+0.0096, +0.0651]` vs `0.425`, `+0.0068` over Wave 1 Champion) — subject to `~4.6%` pos / `~6.4%` neg precomputed-store misses on `ens3_v2A`'s Top-100 shortlist (see §2.3 for coverage confounding).
- **Single external check on `CASMI 2022 transfer` (`468`) and `CASMI 2017` (`164`) (read once after locking on folds 0–4):**
  - Ranker-alone `CASMI 2022` unseen (`396`): solo `v2_A = 0.2841` (**`+0.0785 [+0.0485, +0.1087]`** vs `sim67_timstof`; `key172 +0.0925 [+0.0480, +0.1380]`; `unseen_neg_only +0.1277 [+0.0774, +0.1798]`; `PubChem 201 +0.0828 [+0.0412, +0.1264]`). `ens3_v2A` gains **`+0.0461 [+0.0190, +0.0746]`** on `key172` and **`+0.0572 [+0.0289, +0.0874]`** on `unseen_neg_only` vs `base3`.
  - Full `0.425` pipeline `CASMI 2022`: `all 468 = 0.4726` (**`+0.0107 [+0.0001, +0.0218]`** vs `0.425`), `key172 = 0.4753` (`+0.0135` vs `0.425`, `+0.0082` vs `t2_ens`, `+0.0051` vs `e2b_iso`), `PubChem 201 = 0.3390` (`+0.0122` vs `0.425`, zero PubChem harm!), `unseen pos_only = 0.4421` (`+0.0126 [+0.0005, +0.0256]` vs `0.425`), `unseen neg_only = 0.3933` (`+0.0192` vs `e2b_iso`). `CASMI 2017`: `all 164 = 0.6261` (**`+0.0331 [+0.0094, +0.0605]`** vs `0.425`), `unseen 49 = 0.5467` (**`+0.0566 [+0.0066, +0.1164]`** vs `0.425`).
  - Locked Wave 1 + `Ranker-v2` Mega-Stack (`Mega_ens3_v2A_w1_ae_ts`, fixed `0.425` weights, offline precomputed stores): vs `0.425` reaches **`0.5264`** on `key172` (`+0.0646 [+0.0243, +0.1061]`; `S5 = 0.5107`, `+0.0593`) and **`0.3593`** on `PubChem 201` (`+0.0325`). Incremental deltas over `W1_t2_ae_ts` in the offline precomputed-store evaluation are flat/mixed (`key172 +0.0004 nolib / +0.0023 S5`, `PubChem 201 +0.0034`, `N-family only +0.0061`, while `H-family only -0.0103` and `CASMI 2017 all -0.0165`) and require live `100%`-coverage simulation and Wave 2 combiner calibration to isolate cleanly (see §3.3 for full locked table and exploratory Orbitrap-routed footnote).

---

## 1. Training Runs, Checkpoints & Compute Spend

Both arms trained simultaneously on `2× Colab L4` (`--gpu L4 --fallback-gpu ""`, zero Modal usage, isolated configs `e2v2-a-85325` and `e2v2-b-85325`) via `pipeline/results/ranker_v2/scripts/colab_ranker_v2.py`. Both VMs stopped cleanly on exit (`0` active Colab sessions).

| Arm | Run name | Simulated adducts & weights | Total spectra | Elapsed (L4) | Best ep | Val `rest` MRR@25 | Val `all` MRR@25 | Checkpoint (`last.pt`, 405 MB) | SHA-256 (`last.pt`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **A (Winner)** | `ranker_v2_mp50_35_15` | `pos_mh:50,neg_mh:35,neg_formate:15` | 11,813,794 | 19,772.8 s (5.49 h) | 30 | **0.7168** | **0.7121** | `build/ranker_v2/rankers/ranker_v2_mp50_35_15/last.pt` | `75d971a98aadf4c43f45b124bbed1146086849f1e4d587e53a6371442f4c2dd3` |
| **B** | `ranker_v2_mp60_40` | `[M+H]+:60,[M-H]-:40` (no formate) | 8,558,102 | 19,679.3 s (5.47 h) | 30 | 0.7123 | 0.7090 | `build/ranker_v2/rankers/ranker_v2_mp60_40/last.pt` | `faa3732c64b92a3353d8ad4e1948190b9c0db5f246ad6049963939d7aa4c73c7` |

- **Identical epoch-30 parameter tensors (`best.pt` / `last.pt`):** Both arms peaked at epoch 30 (`best.pt` and `last.pt` contain identical parameter tensors; duplicate `best.pt` copies were removed locally to keep `build/` compact while preserving `best.sha256` and `last.sha256`).
- **Zero-leakage audit (both arms):** `simulated.library_molecules = 0`, `benchmark_keys_or_aliases = 0`, `listed_exclusions = 0`, `without_fingerprint = 0`, `exact_formula.runtime_leakage_keys = 0`, `runtime_leakage_ik14 = 0`, `self_hits = 0`, `train_molecules_matched = 1,070,535 / 1,080,962 (99.04%)`, `exact_hit_share = 85.71%`.
- **Compute units:** `2261.09 -> 2229.48` = **`31.61 CU`** for both 30-epoch arms combined (cap `<= 45 CU`; plus `~1.06 CU` in Phase 1 L4 benchmark development & final run per [L4_OPTIMIZATION.md](L4_OPTIMIZATION.md) = `~32.67 CU` total).

---

## 2. Development Evaluation (Folds 0–4, Locked Before CASMI)

Evaluation covers all four development datasets (`enveda_natural_products` `171`, `timsbench_plant_standards` `17`, `public_natural_products` `867` unseen, `gnps_timstof_stress` `2,347` unseen; `3,402` pooled unseen molecules; `1,055` natural-product unseen molecules). All pipeline runs hold the shipped `0.425` combiner weights fixed (`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`).

### 2.1 Tier 1 — Ranker-Alone (Pooled Dev Folds 0–4)

| Slice | Comparison | Base | Variant | Paired diff [95% CI] |
|---|---|---:|---:|---|
| **Dev pooled (`n = 3,402`)** | `v2_A` vs `sim67_timstof` | 0.2827 | **0.2981** | **+0.0154 [+0.0054, +0.0255]** |
| Dev pooled (`n = 3,402`) | `v2_B` vs `sim67_timstof` | 0.2827 | 0.2950 | +0.0123 [+0.0024, +0.0220] |
| **Dev pooled (`n = 3,402`)** | **`ens3_v2A` vs `base3`** | 0.3272 | **0.3523** | **+0.0251 [+0.0189, +0.0314]** |
| **Dev pooled (`n = 3,402`)** | **`ens3_v2A` vs `t2_ens`** | 0.3366 | **0.3523** | **+0.0157 [+0.0095, +0.0218]** |
| Dev pooled (`n = 3,402`) | `ens3_v2B` vs `t2_ens` | 0.3366 | 0.3463 | +0.0096 [+0.0038, +0.0156] |
| **Dev pooled (`n = 3,402`)** | **`ens3_v2A` vs `ens3_v2B`** | 0.3463 | **0.3523** | **+0.0060 [+0.0013, +0.0108]** |
| Dev pooled (`n = 3,402`) | `ens4_v2A_s67t` vs `t2_ens` | 0.3366 | 0.3541 | +0.0175 [+0.0126, +0.0225] |
| **NP pooled (`n = 1,055`)** | `v2_A` vs `sim67_timstof` | 0.2816 | **0.3308** | **+0.0492 [+0.0303, +0.0682]** |
| **NP pooled (`n = 1,055`)** | **`ens3_v2A` vs `base3`** | 0.3411 | **0.3840** | **+0.0429 [+0.0314, +0.0546]** |
| **NP pooled (`n = 1,055`)** | **`ens3_v2A` vs `t2_ens`** | 0.3573 | **0.3840** | **+0.0267 [+0.0154, +0.0384]** |
| NP pooled (`n = 1,055`) | `ens3_v2B` vs `t2_ens` | 0.3573 | 0.3771 | +0.0198 [+0.0083, +0.0314] |
| NP pooled (`n = 1,055`) | `ens4_v2A_s67t` vs `t2_ens` | 0.3573 | 0.3882 | +0.0308 [+0.0213, +0.0408] |
| NP `neg-spec-only` (`n = 740`) | `v2_A` vs `sim67_timstof` | 0.1828 | **0.2568** | **+0.0740 [+0.0524, +0.0956]** |
| NP `neg-spec-only` (`n = 740`) | `ens3_v2A` vs `t2_ens` | 0.2466 | **0.2904** | **+0.0437 [+0.0287, +0.0590]** |
| NP `non-[M+H]+` (`n = 870`) | `v2_A` vs `sim67_timstof` | 0.1925 | **0.2678** | **+0.0753 [+0.0550, +0.0959]** |
| NP `non-[M+H]+` (`n = 870`) | `ens3_v2A` vs `t2_ens` | 0.2615 | **0.2982** | **+0.0367 [+0.0237, +0.0498]** |
| NP `formate` (`n = 43`) | `v2_A` vs `sim67_timstof` | 0.2199 | **0.2679** | +0.0479 [-0.0320, +0.1244] |
| GNPS (`n = 2,347`, 100% pos) | `v2_A` vs `sim67_timstof` | 0.2832 | **0.2834** | +0.0002 [-0.0118, +0.0121] |
| GNPS (`n = 2,347`, 100% pos) | `ens3_v2A` vs `t2_ens` | 0.3273 | **0.3380** | **+0.0107 [+0.0034, +0.0179]** |

### 2.2 Tier 2 — Full `0.425` Baseline Pipeline (Fixed Weights, Legacy GLACIER + Legacy Library)

| Dataset / Slice | Variant | `nolib` | vs `0.425` [95% CI] | vs `t2_ens` | vs `e2b_iso` | `twins` (vs `0.425`) | `noref` (vs `0.425`) |
|---|---|---:|---|---:|---:|---:|---:|
| **Dev pooled (`3,402`)** | **`ens3_v2A`** | **0.6454** | **+0.0087 [+0.0046, +0.0129]** | **+0.0042** | **+0.0058** | — | — |
| Dev pooled (`3,402`) | `ens3_v2B` | 0.6420 | +0.0053 [+0.0013, +0.0093] | +0.0008 | +0.0024 | — | — |
| Dev pooled (`3,402`) | `ens4_v2A_s67t` | 0.6434 | +0.0067 [+0.0022, +0.0112] | +0.0021 | +0.0038 | — | — |
| **NP pooled (`1,055`)** | **`ens3_v2A`** | **0.6906** | **+0.0107 [+0.0027, +0.0187]** | **+0.0051** | **+0.0103 [+0.0023, +0.0182]** | **0.7318 (+0.0065)** | **0.6022 (+0.0091)** |
| NP pooled (`1,055`) | `ens3_v2B` | 0.6879 | +0.0080 [-0.0003, +0.0164] | +0.0024 | +0.0076 | 0.7295 (+0.0042) | 0.6001 (+0.0069) |
| NP pooled (`1,055`) | `ens4_v2A_s67t` | 0.6893 | +0.0094 [+0.0011, +0.0182] | +0.0039 | +0.0090 | 0.7288 (+0.0034) | 0.6011 (+0.0079) |
| NP pooled (`1,055`) | `ens4_v2AB` | 0.6859 | +0.0060 [-0.0033, +0.0154] | +0.0004 | +0.0056 | 0.7302 (+0.0049) | 0.6000 (+0.0068) |
| NP `dual` (`592`) | `ens3_v2A` | **0.6925** | **+0.0143 [+0.0035, +0.0254]** | +0.0074 | **+0.0123 [+0.0013, +0.0235]** | **0.7290 (+0.0092)** | 0.5931 (+0.0109) |
| NP `neg_only` (`148`) | `ens3_v2A` | **0.6150** | +0.0003 [-0.0226, +0.0227] | +0.0175 | **+0.0297 [+0.0049, +0.0565]** | **0.6653 (+0.0125)** | 0.5412 (+0.0107) |
| Enveda (`171`) | `ens3_v2A` | 0.8455 | +0.0035 [-0.0135, +0.0212] | +0.0068 | **+0.0198 [+0.0039, +0.0386]** | 0.8610 (-0.0036) | 0.7168 (-0.0013) |
| Enveda (`171`) | `ens4_v2A_s67t` | **0.8478** | +0.0059 [-0.0136, +0.0259] | +0.0092 | **+0.0222 [+0.0043, +0.0423]** | 0.8576 (-0.0070) | 0.7198 (+0.0016) |
| TIMS Bench (`17`) | all 5 variants | **0.9412** | +0.0392 [0.0, +0.1176] | +0.0000 | +0.0294 | 0.9412 (+0.0000) | 0.8015 (+0.0098) |
| Public NP (`867`) | `ens3_v2A` | **0.6551** | **+0.0115 [+0.0026, +0.0204]** | +0.0049 | +0.0080 | **0.7022 (+0.0086)** | 0.5757 (+0.0111) |
| GNPS (`2,347`) | `ens3_v2A` | **0.6251** | **+0.0078 [+0.0031, +0.0126]** | +0.0038 | +0.0038 | — | — |

Direct paired Arm A vs Arm B on `3,402` unseen in full `0.425` pipeline: **`+0.0034 [+0.0002, +0.0065]`**.

### 2.3 Tier 3 — Stacked on Wave 1 Champion (`s3_arm3` pos + `s2_neg` neg + `fmax_ent` lib, Fixed `0.425` Weights)

Note on simulator store coverage: the precomputed Wave 1 stores were built for `t2_cross`'s Top-100 shortlist (`99.0%–99.2%` `s2_neg` hit rate on `W1_t2_ae_ts`). Because `Ranker-v2` promotes different candidates into the Top-100 shortlist, `~6.4%` of `ens3_v2A` negative shortlist rows and `~4.6%` of `ens3_v2A`'s own positive shortlist rows miss the precomputed stores (the `~91.8%–93.1%` `pos_s3_arm3` hit rates recorded in `eval_summary_*.json` are union hit rates across all 7 evaluated shortlists, not `ens3_v2A` alone). Positive misses fall back to release GLACIER and negative misses fall back to `0.0` (`empty_sim` in `eval_ranker_v2.py`), which introduces **bi-directional confounding** (penalizing missed negative decoys can help on ~99% of molecules while hurting on the ~1% where the true answer itself is missed), so these offline Tier 3 numbers are **not** a strict lower bound and live simulation on `ens3_v2A`'s shortlist is required for an unconfounded Wave 1 + `Ranker-v2` comparison.

| Dataset (`n`) | Variant | `nolib` | vs `0.425` [95% CI] | vs `W1_t2_ae_ts` [95% CI] | `S5_tw` vs `0.425` / vs `W1` | `S5_nr` vs `W1` |
|---|---|---:|---|---|---|---:|
| **Dev pooled (`3,402`)** | `W1_t2_ae_ts` | 0.6603 | +0.0236 [+0.0171, +0.0301] | +0.0000 | +0.0251 / +0.0000 | +0.0000 |
| **Dev pooled (`3,402`)** | **`Mega_ens3_v2A_w1_ae_ts`** | **0.6620** | **+0.0253 [+0.0188, +0.0319]** | **+0.0017 [-0.0021, +0.0055]** | **+0.0276 / +0.0025 [-0.0002, +0.0051]** | **+0.0025** |
| Dev pooled (`3,402`) | `Mega_ens3_v2B_w1_ae_ts` | 0.6589 | +0.0222 [+0.0158, +0.0287] | -0.0014 [-0.0052, +0.0023] | +0.0252 / +0.0002 | -0.0006 |
| Dev pooled (`3,402`) | `Mega_ens4_v2A_s67t_w1_ae_ts` | 0.6597 | +0.0230 [+0.0162, +0.0297] | -0.0006 [-0.0039, +0.0027] | +0.0258 / +0.0007 | +0.0012 |
| **NP pooled (`1,055`)** | `W1_t2_ae_ts` | 0.7243 | +0.0444 [+0.0317, +0.0571] | +0.0000 | +0.0457 / +0.0000 | +0.0000 |
| NP pooled (`1,055`) | `Mega_ens3_v2A_w1_ae_ts` | 0.7248 | +0.0449 [+0.0321, +0.0580] | +0.0005 [-0.0056, +0.0066] | **+0.0463 / +0.0006** | +0.0002 |
| NP pooled (`1,055`) | `Mega_ens4_v2A_s67t_w1_ae_ts` | 0.7272 | +0.0474 [+0.0342, +0.0609] | +0.0030 [-0.0026, +0.0086] | +0.0461 / +0.0005 | +0.0023 |
| NP pooled (`1,055`) | `Mega_ens4_v2AB_w1_ae_ts` | **0.7290** | **+0.0492 [+0.0359, +0.0621]** | +0.0047 [-0.0024, +0.0119] | +0.0461 / +0.0004 | +0.0030 |
| Enveda (`171`) | `W1_t2_ae_ts` | 0.8720 | +0.0301 [+0.0045, +0.0576] | +0.0000 | +0.0595 / +0.0000 | +0.0000 |
| **Enveda (`171`)** | **`Mega_ens3_v2A_w1_ae_ts`** | **0.8788** | **+0.0369 [+0.0096, +0.0651]** | **+0.0068 [-0.0109, +0.0240]** | +0.0554 / -0.0040 | **+0.0097** |
| GNPS (`2,347`) | `W1_t2_ae_ts` | 0.6315 | +0.0142 [+0.0068, +0.0218] | +0.0000 | +0.0158 / +0.0000 | +0.0000 |
| **GNPS (`2,347`)** | **`Mega_ens3_v2A_w1_ae_ts`** | **0.6338** | **+0.0165 [+0.0092, +0.0239]** | **+0.0023 [-0.0024, +0.0070]** | **+0.0191 / +0.0033** | **+0.0037** |

Direct paired Arm A vs Arm B on `3,402` unseen in Wave 1 Mega-Stack: **`+0.0031 [+0.0001, +0.0062]`** (`nolib`) and **`+0.0023 [+0.0002, +0.0045]`** (`S5_tw`).

**Folds 0–4 Lock Decision:** Lock **`ens3_v2A` (`v2_A + sim67 + final30B`)** as the primary 3-way champion, with **`ens4_v2A_s67t`** and **`ens4_v2AB`** as secondary 4-way candidates (and Arm B `ens3_v2B` included transparently in the single external read).

---

## 3. Single External Check Read (`CASMI 2022 transfer` & `CASMI 2017`)

Read once after locking on folds 0–4 (`--external`).

### 3.1 Tier 1 — Ranker-Alone on CASMI

| Dataset / Slice (`n`) | Comparison | Base | Variant | Paired diff [95% CI] |
|---|---|---:|---:|---|
| CASMI 2022 `all` (`468`) | `v2_A` vs `sim67_timstof` | 0.2222 | **0.2917** | **+0.0695 [+0.0421, +0.0963]** |
| CASMI 2022 `unseen` (`396`) | `v2_A` vs `sim67_timstof` | 0.2056 | **0.2841** | **+0.0785 [+0.0485, +0.1087]** |
| **CASMI 2022 `key172` (`172`)** | `v2_A` vs `sim67_timstof` | 0.1790 | **0.2714** | **+0.0925 [+0.0480, +0.1380]** |
| **CASMI 2022 `PubChem 201` (`201`)** | `v2_A` vs `sim67_timstof` | 0.2044 | **0.2873** | **+0.0828 [+0.0412, +0.1264]** |
| CASMI 2022 `unseen_pos_only` (`229`) | `v2_A` vs `sim67_timstof` | 0.2291 | **0.2723** | **+0.0432 [+0.0083, +0.0797]** |
| **CASMI 2022 `unseen_neg_only` (`165`)** | `v2_A` vs `sim67_timstof` | 0.1754 | **0.3032** | **+0.1277 [+0.0774, +0.1798]** |
| CASMI 2022 `unseen_neg_only` (`165`) | `v2_A` vs `v2_B` | 0.2683 | **0.3032** | **+0.0349 [+0.0063, +0.0641]** |
| **CASMI 2022 `key172` (`172`)** | **`ens3_v2A` vs `base3`** | 0.1944 | **0.2405** | **+0.0461 [+0.0190, +0.0746]** |
| **CASMI 2022 `key172` (`172`)** | **`ens3_v2A` vs `t2_ens`** | 0.1974 | **0.2405** | **+0.0431 [+0.0187, +0.0693]** |
| CASMI 2022 `key172` (`172`) | `ens4_v2AB` vs `base3` | 0.1944 | **0.2598** | **+0.0654 [+0.0324, +0.1008]** |
| CASMI 2022 `PubChem 201` (`201`) | `ens3_v2A` vs `t2_ens` | 0.2580 | **0.2992** | **+0.0412 [+0.0138, +0.0693]** |
| CASMI 2022 `unseen_neg_only` (`165`) | `ens3_v2A` vs `t2_ens` | 0.1907 | **0.2551** | **+0.0644 [+0.0324, +0.0967]** |
| CASMI 2017 `all` (`164`) | `ens3_v2A` vs `base3` | 0.3657 | **0.4192** | **+0.0535 [+0.0231, +0.0865]** |
| CASMI 2017 `unseen` (`49`) | `ens3_v2A` vs `t2_ens` | 0.2735 | **0.3317** | **+0.0583 [+0.0202, +0.1007]** |

### 3.2 Tier 2 — Full `0.425` Baseline Pipeline (`stage.run()`, Fixed Weights) on CASMI

| Dataset / Slice (`n`) | Variant | `nolib` | vs `0.425` [95% CI] | vs `t2_ens` | vs `e2b_iso` | `twins` (vs `0.425`) | `noref` (vs `0.425`) |
|---|---|---:|---|---:|---:|---:|---:|
| CASMI 2022 `all` (`468`) | **`ens3_v2A`** | **0.4726** | **+0.0107 [+0.0001, +0.0218]** | +0.0049 | +0.0013 | 0.4751 (+0.0098) | 0.4576 (+0.0107) |
| CASMI 2022 `all` (`468`) | `ens3_v2B` | 0.4691 | +0.0072 [-0.0033, +0.0177] | +0.0014 | -0.0022 | 0.4708 (+0.0056) | 0.4530 (+0.0061) |
| CASMI 2022 `all` (`468`) | `ens4_v2A_s67t` | **0.4733** | **+0.0114 [+0.0004, +0.0225]** | +0.0056 | +0.0020 | 0.4777 (+0.0125) | 0.4593 (+0.0124) |
| **CASMI 2022 `key172` (`172`)** | **`ens3_v2A`** | **0.4753** | +0.0135 [-0.0041, +0.0310] | +0.0082 | +0.0051 | **0.4632 (+0.0118)** | **0.4632 (+0.0118)** |
| CASMI 2022 `key172` (`172`) | `ens3_v2B` | 0.4700 | +0.0082 [-0.0123, +0.0284] | +0.0029 | -0.0002 | 0.4580 (+0.0066) | 0.4580 (+0.0066) |
| CASMI 2022 `key172` (`172`) | `ens4_v2A_s67t` | **0.4762** | +0.0144 [-0.0054, +0.0347] | +0.0090 | +0.0060 | **0.4671 (+0.0157)** | **0.4671 (+0.0157)** |
| **CASMI 2022 `PubChem 201` (`201`)** | **`ens3_v2A`** | **0.3390** | +0.0122 [-0.0024, +0.0279] | +0.0070 | +0.0060 | 0.3352 (+0.0119) | 0.3352 (+0.0119) |
| CASMI 2022 `PubChem 201` (`201`) | `ens4_v2A_s67t` | **0.3396** | **+0.0128 [+0.0012, +0.0264]** | +0.0076 | +0.0067 | 0.3367 (+0.0134) | 0.3367 (+0.0134) |
| CASMI 2022 `unseen pos_only` (`229`) | **`ens3_v2A`** | **0.4421** | **+0.0126 [+0.0005, +0.0256]** | -0.0022 | -0.0072 | 0.4332 (+0.0092) | 0.4278 (+0.0113) |
| CASMI 2022 `unseen neg_only` (`165`) | **`ens3_v2A`** | **0.3933** | +0.0099 [-0.0125, +0.0317] | +0.0166 | +0.0192 | 0.3914 (+0.0141) | 0.3909 (+0.0139) |
| CASMI 2022 `unseen neg_only` (`165`) | `ens4_v2A_s67t` | **0.3987** | +0.0154 [-0.0061, +0.0374] | **+0.0220 [+0.0081, +0.0395]** | **+0.0246 [+0.0082, +0.0447]** | 0.3960 (+0.0187) | 0.3957 (+0.0187) |
| CASMI 2017 `all` (`164`) | **`ens3_v2A`** | **0.6261** | **+0.0331 [+0.0094, +0.0605]** | +0.0055 | -0.0047 | 0.7333 (+0.0091) | 0.5110 (+0.0202) |
| CASMI 2017 `all` (`164`) | `ens4_v2A_s67t` | **0.6379** | **+0.0449 [+0.0206, +0.0723]** | **+0.0174 [+0.0005, +0.0362]** | +0.0071 | 0.7427 (+0.0184) | 0.5222 (+0.0314) |
| CASMI 2017 `unseen` (`49`) | **`ens3_v2A`** | **0.5467** | **+0.0566 [+0.0066, +0.1164]** | +0.0023 | -0.0092 | 0.6061 (+0.0140) | 0.4809 (+0.0441) |
| CASMI 2017 `unseen` (`49`) | `ens4_v2A_s67t` | **0.5724** | **+0.0823 [+0.0286, +0.1441]** | +0.0280 | +0.0165 | 0.6270 (+0.0348) | 0.5054 (+0.0687) |

### 3.3 Tier 3 — Wave 1 + `Ranker-v2` Mega-Stack on CASMI (Fixed `0.425` Weights)

Precomputed store coverage on CASMI (Top-100 shortlist): across the 7-pack union, `s3_arm3 pos35` hit rate is `91.46%` on CASMI 2022 (`2,201` misses; `2/203` true answers missed) and `91.91%` on CASMI 2017 (`0/139` true answers missed), while `ens3_v2A`'s own positive shortlist hit rate is `~95.4%`. For `s2_neg`, `ens3_v2A` hits `93.47%` vs `98.72%` (`W1_t2_ae_ts`) on CASMI 2022 (`2/166` true answers missed) and `94.73%` vs `99.11%` on CASMI 2017 (`0/91` true answers missed). As in §2.3, negative misses score `0.0` (bi-directional confounding on decoys vs true answers), so live 100%-coverage simulation is needed for an unconfounded Mega-Stack read. Polarity slices below are GLACIER-comparable adduct families (`H-family only`, `n=226`; `N-family only`, `n=183`), which differ from Tier 1/2's unseen-all-adduct slices (`229`/`165`).

| Dataset / Slice (`n`) | Variant | `nolib` | vs `0.425` [95% CI] | vs `W1_t2_ae_ts` [95% CI] | `S5_tw` (vs `0.425` / vs `W1`) | `S5_nr` (vs `0.425` / vs `W1`) |
|---|---|---:|---|---|---|---|
| **CASMI 2022 `key172` (`172`)** | `W1_t2_ae_ts` | 0.5259 | +0.0641 [+0.0238, +0.1062] | +0.0000 | 0.5084 (+0.0570 / +0.0000) | 0.5084 (+0.0570 / +0.0000) |
| **CASMI 2022 `key172` (`172`)** | **`Mega_ens3_v2A_w1_ae_ts`** | **0.5264** | **+0.0646 [+0.0243, +0.1061]** | **+0.0004 [-0.0146, +0.0157]** | **0.5107 (+0.0593 / +0.0023)** | **0.5107 (+0.0593 / +0.0023)** |
| CASMI 2022 `key172` (`172`) | `Mega_ens3_v2A_w1_mh35_ts` | 0.5281 | +0.0663 [+0.0267, +0.1075] | +0.0022 [-0.0106, +0.0143] | 0.5126 (+0.0612 / +0.0042) | 0.5126 (+0.0612 / +0.0042) |
| CASMI 2022 `key172` (`172`) | `Mega_ens4_v2A_s67t_w1_ae_ts` | 0.5266 | +0.0648 [+0.0255, +0.1048] | +0.0006 [-0.0136, +0.0143] | 0.5111 (+0.0597 / +0.0027) | 0.5111 (+0.0597 / +0.0027) |
| CASMI 2022 `PubChem 201` (`201`) | `W1_t2_ae_ts` | 0.3560 | +0.0292 [+0.0049, +0.0552] | +0.0000 | 0.3506 (+0.0274 / +0.0000) | 0.3506 (+0.0274 / +0.0000) |
| **CASMI 2022 `PubChem 201` (`201`)** | **`Mega_ens3_v2A_w1_ae_ts`** | **0.3593** | **+0.0325 [+0.0053, +0.0613]** | **+0.0034 [-0.0128, +0.0208]** | 0.3516 (+0.0284 / +0.0010) | 0.3516 (+0.0284 / +0.0010) |
| CASMI 2022 `all` (`468`) | `W1_t2_ae_ts` | 0.5008 | +0.0389 [+0.0185, +0.0602] | +0.0000 | 0.5006 (+0.0353 / +0.0000) | 0.4826 (+0.0357 / +0.0000) |
| CASMI 2022 `all` (`468`) | `Mega_ens3_v2A_w1_ae_ts` | 0.4998 | +0.0378 [+0.0167, +0.0599] | -0.0010 [-0.0109, +0.0089] | 0.5007 (+0.0355 / +0.0001) | 0.4817 (+0.0347 / -0.0009) |
| CASMI 2022 `GLACIER-comparable H-family only` (`226`) | `Mega_ens3_v2A_w1_ae_ts` | 0.5687 | +0.0254 [-0.0038, +0.0550] | -0.0103 [-0.0235, +0.0023] | 0.5704 (+0.0197 / -0.0106) | 0.5409 (+0.0160 / -0.0104) |
| **CASMI 2022 `GLACIER-comparable N-family only` (`183`)** | **`Mega_ens3_v2A_w1_ae_ts`** | **0.4637** | **+0.0609 [+0.0215, +0.1005]** | **+0.0061 [-0.0120, +0.0248]** | **0.4625 (+0.0563 / +0.0094)** | **0.4554 (+0.0623 / +0.0064)** |
| CASMI 2017 `all` (`164`) | `W1_t2_ae_ts` | 0.6976 | +0.1046 [+0.0616, +0.1507] | +0.0000 | 0.7702 (+0.0459 / +0.0000) | 0.6540 (+0.1631 / +0.0000) |
| CASMI 2017 `all` (`164`) | `Mega_ens3_v2A_w1_ae_ts` | 0.6811 | +0.0881 [+0.0442, +0.1334] | -0.0165 [-0.0347, +0.0002] | 0.7626 (+0.0383 / -0.0076) | 0.6372 (+0.1463 / -0.0168) |
| CASMI 2017 `unseen` (`49`) | `Mega_ens3_v2A_w1_ae_ts` | 0.6033 | +0.1132 [+0.0455, +0.1861] | -0.0053 [-0.0431, +0.0302] | **0.6820 (+0.0899 / +0.0013)** | 0.5788 (+0.1420 / -0.0053) |
| CASMI 2017 `unseen` (`49`) | `Mega_ens4_v2AB_w1_ae_ts` | **0.6216** | **+0.1315 [+0.0660, +0.2010]** | +0.0130 [-0.0348, +0.0612] | **0.6887 (+0.0966 / +0.0080)** | **0.5971 (+0.1604 / +0.0130)** |

> **Exploratory footnote (not evaluated or locked on dev folds 0–4):** `eval_summary_ext_casmi_w1.json` also recorded an exploratory Orbitrap-matched negative routing setting (`w1_mh35_auto`, matching CASMI 2022's Orbitrap spectra; identical to `timsTOF` on timsTOF tests): `W1_t2_mh35_auto` scored `0.5377` on `key172` (`+0.0759` vs `0.425`), and `Mega_ens3_v2A_w1_mh35_auto` scored `0.5456` on `key172` (`+0.0838` vs `0.425`, `+0.0079` vs `W1_t2_mh35_auto`; `PubChem 201 = 0.3677`; `all = 0.5073`; `N-family only = 0.4830`). Because `w1_mh35_auto` was not locked on folds 0–4, it is excluded from the headline comparison above.

---

## 4. Key Takeaways & Proposed Integrator Actions

1. **Adopt Arm A (`ranker_v2_mp50_35_15`) as the `Ranker-v2` checkpoint** and `ens3_v2A = mean(v2_A, sim67, final30B)` as the drop-in 3-way ranker ensemble (exact same 3-model inference cost as `t2_ens` and `0.425`).
2. **Formate (`[M+CH2O2-H]-`) training data helped across the board:** Arm A (`50:35:15`) beat Arm B (`60:40`) significantly across all `3,402` unseen dev molecules in all three evaluation tiers, AND beat Arm B on `CASMI 2022` `key172`, `PubChem 201`, and `unseen_neg_only` (`+0.0349 [+0.0063, +0.0641]` solo).
3. **Zero PubChem-only regression:** Keeping exact-formula hard negatives strictly as `NEGATIVES ONLY` (zero PubChem positives) delivered `+0.0122` on CASMI 2022 `PubChem 201` in `0.425` and `+0.0325` (`+0.0034` over Wave 1) in Mega-Stack.
4. **Recommended next integration steps (for integrator / Wave 2):**
   - Run live `s3_arm3` and `s2_neg` simulations on `ens3_v2A`'s newly shortlisted `~4.6%` pos / `~6.4%` neg SMILES to eliminate precomputed-store coverage confounding on `H-family` and `N-family` slices.
   - Test Wave 2 combiner weight calibration on folds 0–4 now that both negative-mode ranker and negative-mode GLACIER are dramatically stronger than when the `0.425` weights were fitted (remembering not to lower spectral evidence weights!).
   - Keep `ens4_v2A_s67t` (`+0.0144` on CASMI 2022 `key172` and `+0.0449` on CASMI 2017 in `0.425`) as a ready 4-way option if a 4-model inference budget is acceptable.

---

## 5. Reproducibility, Verification & Hygiene

- **Tests:** `.venv/bin/python -m pytest -q pipeline/tests` passed (`517 passed, 15 skipped, 0 failed`; `test_ranker_v2_fast.py` covers 13 parity, speed-flag, multi-polarity loader, and checkpoint-compatibility tests).
- **Scripts & artifacts in this branch (`exp-ranker-v2`):**
  - Optimized trainer: `pipeline/results/ranker_v2/ranker/`
  - Parallel Colab orchestrator: `pipeline/results/ranker_v2/scripts/colab_ranker_v2.py`
  - 3-tier paired evaluation & Wave 1 stack harness: `pipeline/results/ranker_v2/scripts/eval_ranker_v2.py`
  - L4 speedup & parity report: `pipeline/results/ranker_v2/L4_OPTIMIZATION.md`
  - Compact summaries: `pipeline/results/ranker_v2/train_parallel_summary.json`, `pipeline/results/ranker_v2/eval_summary_dev_np_w1.json`, `pipeline/results/ranker_v2/eval_summary_dev_gnps_A_w1.json`, `pipeline/results/ranker_v2/eval_summary_dev_gnps_B_w1.json`, `pipeline/results/ranker_v2/eval_summary_ext_casmi_w1.json`
- **Disk & Colab:** Worktree `build/` = `1.2 GB` (`< 2.5 GB` budget; root `/` has `41 GB` free). Active Colab sessions = `0` (`2229.48 CU` remaining).
- **Integrator-only files untouched:** `AGENTS.md`, `pipeline/CURRENT.md`, `pipeline/HISTORY.md`, `pipeline/deploy/SUBMISSIONS.md`, and the standard evaluation page were not modified.
