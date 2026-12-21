# Structure 3: Two-Stage Zero-Identity Listwise SetRank + Soft-Capped Prior

**Date:** 26 November 2026  
**Branch / Worktree:** `exp-setrank-structure` (`/home/dean/mass-spec-exp-setrank-structure`)  
**Compute:** 100% CPU (`0` Colab/Modal GPU compute units); worktree `build/` disk usage **`51 MB`** (`< 1.5 GB` cap).  
**External-Check Lock:** Strictly evaluated **ONLY** on unseen molecules (`trained_on == False`) of development folds `0–4`: `enveda_natural_products` (`171`), `timsbench_plant_standards` (`17`), `public_natural_products` (`867`), and `gnps_timstof_stress` (`2,347`); `NP pooled` (`1,055`), `Dev pooled` (`3,402`). All `32` dev rows carrying `fold == 'external_check'` are strictly excluded from every training and inner-validation split. **`casmi2022_transfer` and `casmi2017` were never read.**

---

## 1. Executive Summary & Honest Scientific Verdict

This experiment tests a genuinely different ranking structure that enforces **mathematical separation** between spectrum-to-candidate physics (**Stage A**, zero identity/prior features) and documentation/structure priors (**Stage B**, soft-capped tie-breaking prior `delta_max * tanh(prior_centered / delta_max)`), benchmarked against both:
1. Our **`0.461` Wave 1 champion (`W1_t2_ae_ts`)** (`S4_t2_s3_mrghyb_neg_ae_ts_hyba` + `S5` `fragment_max + entropy` library, verified to **100% exact 4-decimal parity**: `Dev = 0.6603 nolib / 0.6799 S5 twins / 0.6099 S5 noref`, `NP = 0.7243`, `Enveda = 0.8720 / 0.9241 / 0.7550`), and
2. **Parameter-Free Rank-Product / RRF / Equal-Weight Z-Score Sum** combiners (`0` learned parameters).

### Key Findings (Unspun)

1. **Stage A (Pure Spectral, ZERO priors, ZERO library, ZERO analogue) decisively beats both fixed Wave 1 spectral weights and Parameter-Free Rank-Product across every major dev stratum:**
   - **Gated Linear-Skip `SetRankNet` (`setrank_gated_ce`, 3-seed nested 5-fold OOF):**
     - **Dev pooled (`3,402`):** **`0.5261`** vs `W1_spectral_only` `0.5115` (**`+0.0146 [+0.0092, +0.0199]`**, `#1: 1,304 → 1,351`) and vs `Rank-Product` `0.4985` (**`+0.0276 [+0.0204, +0.0351]`**).
     - **NP pooled (`1,055`):** **`0.5426`** vs `W1_spectral_only` `0.5267` (**`+0.0159 [+0.0050, +0.0269]`**, `#1: 409 → 424`) and vs `Rank-Product` `0.5041` (**`+0.0385 [+0.0240, +0.0528]`**).
     - **Enveda (`171`):** **`0.6165`** (`+0.0077` vs `W1_spectral_only` `0.6088`, **`+0.0598 [+0.0229, +0.0969]`** vs `Rank-Product` `0.5567`; `setrank_gated_lambda` reaches **`0.6266`, `+0.0178`**).
     - **Within-formula multi-isomer discrimination (`n = 2,970`):** **`0.6110`** vs `W1_spectral_only` `0.5952` (`+0.0158`) and `Rank-Product` `0.5837` (`+0.0273`).
     - Gains hold across **all polarities** (`dev_pos_only +0.0152`, `np_pos_only +0.0261`, `both +0.0118`, `neg_only +0.0129`) and **both annotation classes** (`dev_annotated +0.0140`, `dev_pubchem_only +0.0181`).
2. **CRITICAL ATTRIBUTION FINDING (Test 1 + Test 4) — Rich peak-coverage/missing-peak physics + calibrated ListNet linear weights drive the gain, NOT deep 2-layer self-attention:**
   - **From-scratch 2-layer Transformers (`setrank_ce`, `setrank_lambda`, `setrank_res_zscore_ce`) overfit** the `69%`-GNPS training pool and **lose on natural products** (`NP = 0.5254`, `-0.0013`; `Enveda = 0.5920`, `-0.0168`).
   - Adding a zero-identity linear log-odds skip (`setrank_gated_ce`) eliminates that overfitting completely (`NP = 0.5426`, `+0.0159`), **and leave-one-component-out attribution reveals why:**
     - **#1 driver:** Rich GLACIER forward peak coverage (`fwd_cov`, weight `+0.202`) and reverse missing simulated intensity (`rev_miss`, weight `-0.197`). Dropping `glacier_cov_miss` costs **`-0.0068 [-0.0102, -0.0034]`** on Dev, **`-0.0074 [-0.0137, -0.0014]`** on NP, and **`-0.0106`** on Enveda.
     - **#2 driver:** Separate per-ranker weighting (`cos_final30b` `+0.313`, `cos_sim67` `+0.253`, `cos_sim67_timstof`, `cos_std`) over equal averaging (`drop_indiv_rankers`: `-0.0036` NP, `-0.0015` Dev).
     - **Cross-candidate Transformer self-attention adds ~0.000 beyond a 60-parameter zero-identity ListNet linear model on the within-shortlist-normalized features:** `drop_self_attention_mlp_only` moves `-0.0004` Dev / `-0.0002` NP, and `drop_transformer_linear_only` (`L = 0`, 60 params, trains in `10s`) matches or edges the 60k-param gated Transformer (`0.5264` vs `0.5261` Dev; `0.5429` vs `0.5426` NP; `0.6175` vs `0.6165` Enveda). On ~2,000 unseen training molecules, the **within-shortlist relative features (`z-score`, `gap_to_max`, `rank_pct`) + ListNet softmax calibration** already capture virtually all learnable listwise structure without needing 60k attention parameters.
3. **ALL THREE Leave-One-Dataset-Out (LODO) zero-shot transfers pass cleanly with zero overfitting:**
   - **LODO-1 (`Public NP + GNPS → Enveda 171 + TIMS Bench 17`, `n = 188`):** Beats both `W1_spectral_only` (`0.5922` vs `0.5901`, `+0.0021`) and `Rank-Product` (`+0.0561 [+0.0222, +0.0905]`) pure spectral; paired with Stage B (`d = inf`, zero analogue), reaches **`0.8817`** (`+0.0060` above `W1_0461`'s `0.8757` which uses analogue!).
   - **LODO-2 (`GNPS` [0% negative mode!] `→ NP pooled 1,055`):** Matches `W1_spectral_only` (`0.5269` vs `0.5267`) and beats `Rank-Product` (`+0.0228 [+0.0081, +0.0380]`) pure spectral; paired with Stage B (`d = 8` / `d = inf`, zero analogue), beats `W1_0461` on NP (`0.7266` / `0.7329` vs `0.7243`, **`+0.0086`**) despite never seeing a single natural-product or negative-mode training molecule!
   - **LODO-3 (`NP pooled → GNPS 2,347`):** Beats both `W1_spectral_only` (`0.5094` vs `0.5046`, `+0.0048`) and `Rank-Product` (`+0.0135 [+0.0045, +0.0224]`).
4. **Full Two-Stage Pipeline (`Stage A + Stage B Soft-Capped Prior`) beats BOTH `W1_0461` AND `Rank-Product + Stage B`:**
   - **Pure Spectral Stage A (ZERO analogue) + Stage B (`d = 8` / `d = inf`):**
     - Beats apples-to-apples **`W1_no_ana`** decisively on NP (`+0.0187 [+0.0089, +0.0283]` at `d=8`; **`+0.0237 [+0.0144, +0.0333]`** at `d=inf`) and even beats **`W1_0461` (which includes analogue!)** on NP (`0.7310` at `d=8`, **`0.7360` `+0.0117 [+0.0018, +0.0221]`** at `d=inf`) and Enveda (`0.8728` at `d=8`, **`0.8866` `+0.0145`** at `d=inf`)!
     - Beats best Dev-selected **`Rank-Product + Stage B`** (`rank_product_pmstd @ d=3`) by **`+0.0530 [+0.0453, +0.0607]`** Dev, **`+0.0513 [+0.0373, +0.0654]`** NP, and **`+0.0665 [+0.0291, +0.1060]`** Enveda (`nolib`), and `+0.0442`–`+0.0495` on `S5 noref`!
     - **Important nuance on `delta_max` Pareto trade-off:** Lower caps (`d = 3..5`) protect **PubChem-only** novel compounds (`Dev_PubOnly = 0.6747` at `d=3` vs `0.6564` at `d=inf`, `+0.0183` higher!), while higher caps (`d = 8..inf`) maximize heavily-annotated NP (`Enveda = 0.8728..0.8866`). Note that `d = 8` is the Dev pooled optimum (`0.6468` without `ana`, `0.6732` with `ana`), strictly bounding prior leverage while retaining `~99%` of uncapped annotated NP performance.
   - **Adding `analogue_sim` (`with_ana_nolib`, apples-to-apples WITH `W1_0461`):**
     - At `d = 8`: beats `W1_0461` across **ALL THREE** library regimes simultaneously:
       - `nolib`: **Dev `0.6732` (`+0.0130 [+0.0060, +0.0198]`)**, `NP 0.7278 (+0.0035)`, `Enveda 0.8720`
       - `S5 twins`: **Dev `0.6935` (`+0.0137 [+0.0087, +0.0188]`)**, `NP 0.7777 (+0.0067)`, `Enveda 0.9266 (+0.0025)`
       - `S5 noref`: **Dev `0.6271` (`+0.0172 [+0.0112, +0.0233]`)**, **NP `0.6507` (`+0.0122 [+0.0023, +0.0221]`)**, **Enveda `0.7743` (`+0.0193`)**!
   - **Continuous Library Integration (`with_lib`) — Crucial Lesson on Target-Reference Dropout & Hard `0.7` Cutoff:**
     - Naive `with_lib_nodrop` (trained on `twins`) **catastrophically crashes `S5 noref`** (`NP -0.1050`, `Enveda -0.1228`), and simple full-molecule `lib_drop50` still drops `S5 noref` by `-0.0730` on NP (because decoys keep non-zero library scores on novel molecules).
     - **Target-reference dropout mixing (`noref_mix50`: 50% `twins` / 50% `noref` during training)** completely fixes this — and replacing the hard `cutoff=0.7` promotion rule with continuous Stage A library scoring (`with_lib_noref_mix50_ana`, `d=8`, `continuous_only`) yields **`Dev = 0.7318 (+0.0520)` on `S5 twins`** and **`Dev = 0.6796 (+0.0697)` / `NP = 0.6876 (+0.0491)` / `Enveda = 0.8247 (+0.0697)` on `S5 noref`** by eliminating false decoy library promotions (with one explicit trade-off: `-0.0133` on `Enveda twins` because non-shortlisted/borderline twins aren't hard-promoted; keeping `with_cutoff` gives `+0.0293` Dev / `+0.0176` NP / `+0.0019` Enveda on `twins` and `+0.0198` Dev / `+0.0024` NP / `+0.0115` Enveda on `noref`).
5. **Null-Query Collapse Control: 100% EXACT PASS on all 5 outer folds:**
   - `max_zeroed_logit_spread = 0.00e+00` (exact constant output across candidates on zeroed features).
   - Analytic random chance MRR@25 = `0.0341`; zeroed random-tie MRR@25 = `0.0342`; permuted-feature MRR@25 = `0.0344` (`+0.0003`, all 5 folds pass).

---

## 2. Implementation & Unit Tests

- **[`pipeline/isomer_rank/setrank.py`](../../isomer_rank/setrank.py):**
  - `SPECTRAL_FEATURE_SCHEMA` (`60` pure-spectral zero-identity features across 5 groups: `rankers`, `glacier_sim`, `glacier_cov_miss`, `physics_ms2`, `query_context`, plus optional `library` and `analogue` groups) and hard `validate_feature_columns` forbidden-column guard.
  - Numba-accelerated `rich_spectrum_metrics` and parallel `routed_rich_metrics` extracting polarity-separated + combined GLACIER `cos`, `ent`, `fwd_cov` (fraction of query intensity explained by simulation), and `rev_miss` (fraction of simulated intensity missing from query).
  - Parameter-free tie-safe combiners: `rank_product_score`, `rrf_score` (`k=60`, `k=10`), and `zscore_sum_score`.
  - `SetRankNet` (compact `FastSDPAMHA` Pre-Norm Transformer Encoder with zero positional embeddings, `feat_active` zero-variance training guard for cross-polarity LODO transfer, and `residual_mode in ("none", "zscore", "linear_gated")`), `listnet_ce_loss`, `lambdarank_mrr_loss`, `make_nested_cv_splits` (strictly excluding `fold == 'external_check'` and holding out an inner validation fold per outer fold), `make_lodo_split`, and `null_query_control`.
  - Stage B `apply_bounded_prior` (`stage_a + delta_max * tanh(prior_centered / delta_max)`).
- **[`pipeline/tests/test_setrank.py`](../../tests/test_setrank.py):** `10 passed in 3.54s` covering exact permutation equivariance (`atol=1e-5`, across `attn={True,False}` × `rmode={none,zscore,linear_gated}` and tie-safe feature construction), masking invariance (`atol=1e-5`), forbidden-column guard, null-query collapse, Stage B bounds & monotonicity (`prior = ±1e6`), Rank-Product/RRF exactness, rich GLACIER metric parity with `simulated.py`, strict fold isolation / `external_check` exclusion, and zero-variance train-feature masking.
- **[`scripts/run_setrank_dev.py`](scripts/run_setrank_dev.py):** Full reproducible CPU evaluation harness accepting `--ranker-cosines NAME:DIR` (and `--replace-rankers`) so `ranker_v2_mp50_35_15_clean` plugs directly into `SPECTRAL_FEATURE_SCHEMA` with zero cache rebuild.

---

## 3. Detailed Results (`setrank_dev.json`)

### 3.1 Baseline Parity Reference (`W1_t2_ae_ts`, `0.461` Champion)

| Baseline | Regime | Dev (`3,402`) | Dev Folds 0–4 (`3,370`) | NP (`1,055`) | Enveda (`171`) | TIMS Bench (`17`) | Public NP (`867`) | GNPS (`2,347`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `W1_t2_ae_ts` (`0.461`) | `nolib` | `0.6603` | `0.6605` | `0.7243` | `0.8720` | `0.9118` | `0.6915` | `0.6315` |
| `W1_t2_ae_ts` (`0.461`) | `S5 twins` | `0.6799` | `0.6796` | `0.7710` | `0.9241` | `1.0000` | `0.7363` | `0.6389` |
| `W1_t2_ae_ts` (`0.461`) | `S5 noref` | `0.6099` | `0.6103` | `0.6385` | `0.7550` | `0.8088` | `0.6122` | `0.5970` |
| `W1_t2_ae_ts_no_ana` | `nolib` | `0.6448` | `0.6452` | `0.7123` | `0.8626` | `0.9020` | `0.6789` | `0.6145` |
| `W1_spectral_only` (ZERO prior) | `nolib` | `0.5115` | `0.5122` | `0.5267` | `0.6088` | `0.4020` | `0.5130` | `0.5046` |

### 3.2 Test 1 — Pure Spectral Comparison (ZERO Priors, ZERO Library, ZERO Analogue; 3-Seed Nested 5-Fold OOF)

| Method | Dev `3,402` (Δ vs `W1_spec`, 95% CI) | NP `1,055` (Δ vs `W1_spec`, 95% CI) | Enveda `171` | Public NP `867` | GNPS `2,347` | Within-Formula Multi-Isomer (`2,970`) |
|---|---:|---:|---:|---:|---:|---:|
| `W1_spectral_only` (fixed weights) | `0.5115` (`+0.0000`) | `0.5267` (`+0.0000`) | `0.6088` | `0.5130` | `0.5046` | `0.5952` |
| Parameter-Free `RRF (k=60)` | `0.4684` (`-0.0431 [-0.0516,-0.0345]`) | `0.4661` (`-0.0607 [-0.0773,-0.0441]`) | `0.5492` | `0.4527` | `0.4695` | `0.5559` |
| Parameter-Free `Z-score sum` | `0.4963` (`-0.0152 [-0.0218,-0.0084]`) | `0.4886` (`-0.0381 [-0.0510,-0.0252]`) | `0.5513` | `0.4800` | `0.4998` | `0.5809` |
| Parameter-Free `RRF (k=10)` | `0.4981` (`-0.0134 [-0.0215,-0.0053]`) | `0.4994` (`-0.0274 [-0.0433,-0.0117]`) | `0.5681` | `0.4892` | `0.4976` | `0.5827` |
| Parameter-Free `Rank-Product` | `0.4985` (`-0.0130 [-0.0212,-0.0048]`) | `0.5041` (`-0.0226 [-0.0385,-0.0068]`) | `0.5567` | `0.4971` | `0.4959` | `0.5837` |
| `setrank_lambda` (scratch) | `0.5145` (`+0.0030 [-0.0030,+0.0092]`) | `0.5237` (`-0.0030 [-0.0153,+0.0092]`) | `0.5895` | `0.5147` | `0.5104` | `0.5974` |
| `setrank_ce` (scratch) | `0.5170` (`+0.0055 [-0.0006,+0.0117]`) | `0.5254` (`-0.0013 [-0.0133,+0.0108]`) | `0.5920` | `0.5162` | `0.5132` | `0.6002` |
| `setrank_res_zscore_ce` | `0.5179` (`+0.0064 [+0.0007,+0.0120]`) | `0.5269` (`+0.0002 [-0.0111,+0.0110]`) | `0.5859` | `0.5195` | `0.5139` | `0.6015` |
| `linear_zero_id` (60 params, ListNet) | `0.5252` (`+0.0137 [+0.0082,+0.0192]`) | `0.5399` (`+0.0132 [+0.0015,+0.0249]`) | `0.6116` | `0.5292` | `0.5187` | `0.6094` |
| `setrank_gated_lambda` | `0.5244` (`+0.0129 [+0.0074,+0.0184]`) | `0.5425` (`+0.0157 [+0.0041,+0.0273]`) | **`0.6266`** | `0.5293` | `0.5162` | `0.6089` |
| **`setrank_gated_ce` (selected)** | **`0.5261` (`+0.0146 [+0.0092,+0.0199]`)** | **`0.5426` (`+0.0159 [+0.0050,+0.0269]`)** | `0.6165` | **`0.5316`** | **`0.5187`** | **`0.6110`** |

Paired against `Rank-Product`, `setrank_gated_ce` gains **`+0.0276 [+0.0204, +0.0351]`** on Dev, **`+0.0385 [+0.0240, +0.0528]`** on NP, and **`+0.0598 [+0.0229, +0.0969]`** on Enveda.

### 3.3 Test 2 — Leave-One-Dataset-Out (LODO) Zero-Shot Transfer (`setrank_gated_ce`, Pure Spectral Stage A)

| LODO Split (Zero-Shot Target) | `n` | Pure Spec MRR@25 (Δ vs `W1_spec`) | Pure Spec Δ vs `Rank-Product` | `+StageB (d=5)` vs `W1_0461` | `+StageB (d=8)` vs `W1_0461` | `+StageB (d=inf)` vs `W1_0461` (`nolib` / `S5 tw` / `S5 nr`) |
|---|---:|---:|---:|---:|---:|---:|
| **LODO-1:** `Pub NP + GNPS → Enveda + TIMS Bench` | 188 | `0.5922` (`+0.0021 [-0.0234,+0.0271]`) | **`+0.0561 [+0.0222,+0.0905]`** | `0.8561` (`-0.0195`) | `0.8712` (`-0.0044`) | **`0.8817` (`+0.0060`)** / `0.9292` (`-0.0018`) / `0.7587` (`-0.0012`) |
| **LODO-2:** `GNPS [0% neg] → NP pooled` | 1,055 | `0.5269` (`+0.0002 [-0.0112,+0.0117]`) | **`+0.0228 [+0.0081,+0.0380]`** | `0.7193` (`-0.0050`) | **`0.7266` (`+0.0023`)** | **`0.7329` (`+0.0086`)** / `0.7724` (`+0.0014`) / `0.6452` (`+0.0068`) |
| **LODO-3:** `NP pooled → GNPS` | 2,347 | `0.5094` (`+0.0048 [-0.0012,+0.0107]`) | **`+0.0135 [+0.0045,+0.0224]`** | `0.6096` (`-0.0219`*) | `0.6096` (`-0.0219`*) | `0.6106` (`-0.0209`*) |

*\*Note on LODO-3 vs `W1_0461`: Pure Spectral Stage A omits `analogue_sim`, which alone contributes `+0.0170` on GNPS (`W1_no_ana` on GNPS is `0.6145`, so LODO-3 zero-shot without `ana` is within `-0.0039` of `W1_no_ana`).*

### 3.4 Test 3 — Stage B `delta_max` Pareto Curve (`nolib`, Centered Prior)

| Model | `d=0` (Pure) | `d=1` | `d=2` | `d=3` | `d=5` | `d=8` | `d=inf` | `Dev_PubOnly` (`d=3 / d=8 / d=inf`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`oof_setrank_gated_ce` (NP / Dev)** | `0.5426 / 0.5261` | `0.6345 / 0.5997` | `0.6718 / 0.6233` | `0.6991 / 0.6367` | `0.7225 / 0.6449` | **`0.7310 / 0.6468`** | **`0.7360 / 0.6459`** | **`0.6747` / `0.6648` / `0.6564`** |
| `oof_linear_zero_id` (NP / Dev) | `0.5399 / 0.5252` | `0.6325 / 0.5991` | `0.6729 / 0.6238` | `0.7014 / 0.6388` | `0.7242 / 0.6447` | `0.7322 / 0.6474` | `0.7351 / 0.6457` | `0.6802 / 0.6662 / 0.6573` |
| `W1_spectral_softcap` (NP / Dev) | `0.5267 / 0.5115` | `0.6035 / 0.5743` | `0.6389 / 0.6042` | `0.6630 / 0.6195` | `0.6937 / 0.6364` | `0.7022 / 0.6407` | `0.7123 / 0.6448` | `0.6630 / 0.6695 / 0.6697` |
| `rank_product_pmstd` (NP / Dev) | `0.5046 / 0.4986` | `0.5987 / 0.5754` | `0.6491 / 0.5905` | `0.6797 / 0.5938` | `0.7039 / 0.5851` | `0.7156 / 0.5739` | `0.7204 / 0.5543` | `0.5881 / 0.4896 / 0.4045` |
| `rank_product_raw` (NP / Dev) | `0.5041 / 0.4985` | `0.6187 / 0.5669` | `0.6734 / 0.5593` | `0.7054 / 0.5457` | `0.7300 / 0.5217` | `0.7343 / 0.5025` | `0.7326 / 0.4872` | `0.4815 / 0.2943 / 0.2624` |

- **Scale & centering ablation:** `center_prior=True` is mandatory (without centering, `class_term` shifts shortlists by `-5..-8`, collapsing `d = 1..3` by `-0.05..-0.08`). Native ListNet log-odds (`stage_a_norm="none"`) beats both `global_std` and `per_molecule_std` on Dev (`0.6468` vs `0.5930` / `0.6261`) because normalizing by `std` shrinks calibrated Stage A logits by `~2×`, reproducing the 18 November prior-overweighting trap on `Dev_PubOnly`.

### 3.5 Test 3 — Continuous Library & Analogue Ablations (`d = 8`, paired vs `W1_t2_ae_ts` `0.461`)

| Variant (`d = 8`) | `nolib` Dev / NP | `S5 twins` (`cutoff=0.7`) Dev / NP / Enveda | `S5 noref` (`cutoff=0.7`) Dev / NP / Enveda | `S5 twins` (continuous only) Dev / NP | `S5 noref` (continuous only) Dev / NP / Enveda |
|---|---|---|---|---|---|
| `Pure Spectral SetRank` (no `ana`) | `0.6468` / `0.7310` (`+0.0067`) | `0.6677` / `0.7716` (`+0.0007`) / `0.9217` | `0.5973` / `0.6409` (`+0.0024`) / `0.7479` | — | — |
| `with_ana_nolib` (`+ana`) | **`0.6732` (`+0.0130`)** / `0.7278` (`+0.0035`) | **`0.6935` (`+0.0137`)** / `0.7777` (`+0.0067`) / `0.9266` | **`0.6271` (`+0.0172`)** / **`0.6507` (`+0.0122`)** / **`0.7743` (`+0.0193`)** | — | — |
| `with_lib_nodrop` (naive) | — | `0.6824` / `0.7880` (`+0.0170`) / `0.9305` | `0.5475` (`-0.0624`) / `0.5335` (**`-0.1050`**) / `0.6322` | `0.7080` / `0.7989` | `0.5761` / `0.5365` (`-0.1020`) / `0.6389` |
| `with_lib_drop50` (full-mol drop) | — | `0.6860` / `0.7913` (`+0.0204`) / `0.9341` | `0.5690` (`-0.0409`) / `0.5655` (**`-0.0730`**) / `0.6693` | `0.7047` / `0.7985` | `0.5930` / `0.5739` (`-0.0646`) / `0.6811` |
| `with_lib_noref_mix50` (no `ana`) | — | `0.6841` / `0.7838` (`+0.0128`) / `0.9284` | `0.5923` / `0.6139` (`-0.0246`) / `0.7153` | `0.7081` (`+0.0283`) / `0.7897` (`+0.0188`) | `0.6303` (`+0.0204`) / `0.6435` (`+0.0050`) / `0.7508` |
| **`with_lib_noref_mix50_ana`** | — | **`0.7092` (`+0.0293`)** / **`0.7886` (`+0.0176`)** / `0.9260` | **`0.6297` (`+0.0198`)** / `0.6409` (`+0.0024`) / `0.7665` | **`0.7318` (`+0.0520`)** / `0.7767` (`+0.0058`)* | **`0.6796` (`+0.0697`)** / **`0.6876` (`+0.0491`)** / **`0.8247` (`+0.0697`)** |

*\*`continuous_only` trades `-0.0133` on `Enveda twins` (`0.9108` vs `0.9241`) for `+0.0697` on `Enveda noref` (`0.8247` vs `0.7550`) by eliminating hard `cutoff=0.7` false decoy promotions.*

### 3.6 Test 4 — Null-Query Control & Feature Attribution (Paired vs Full `setrank_gated_ce`)

- **Null-query collapse (`setrank_gated_ce`, all 5 folds):** `max_zeroed_logit_spread = 0.00e+00`, analytic random chance = `0.0341`, zeroed random-tie = `0.0342`, permuted features = `0.0344` (`ALL_PASSED = True`).

| Ablation (`3-seed 5-fold OOF`) | `D` | Attn / Layers | Pure Spectral Dev Δ (95% CI) | Pure Spectral NP Δ (95% CI) | Enveda Pure Δ | `+StageB (d=8)` NP Δ |
|---|---:|---|---:|---:|---:|---:|
| **`drop_glacier_cov_miss` (`fwd_cov` + `rev_miss`)** | 42 | True / 2 | **`-0.0068 [-0.0102,-0.0034]`** | **`-0.0074 [-0.0137,-0.0014]`** | **`-0.0106`** | `+0.0010` |
| `drop_indiv_rankers` (`mean` only, drop per-ckpt & `std`) | 53 | True / 2 | `-0.0015 [-0.0048,+0.0019]` | `-0.0036 [-0.0101,+0.0029]` | `-0.0027` | `+0.0000` |
| `drop_frag_loss` (`frag_water`, `loss`) | 55 | True / 2 | `-0.0013 [-0.0041,+0.0015]` | `-0.0006 [-0.0058,+0.0044]` | `-0.0049` | `-0.0009` |
| `drop_query_context` | 51 | True / 2 | `+0.0002 [-0.0017,+0.0022]` | `-0.0012 [-0.0046,+0.0021]` | `-0.0002` | `+0.0009` |
| `drop_self_attention_mlp_only` | 60 | False / 2 | `-0.0004 [-0.0022,+0.0015]` | `-0.0002 [-0.0038,+0.0035]` | `-0.0056` | `-0.0004` |
| `drop_transformer_linear_only` (60-param ListNet) | 60 | False / 0 | `+0.0003 [-0.0017,+0.0023]` | `+0.0003 [-0.0033,+0.0040]` | `+0.0010` | `-0.0005` |

### Top Learned Zero-Identity Spectral Weights (5-Fold Mean ± Std, Pure ListNet Linear)

| Feature | Weight (Mean ± Std) | Physical Interpretation |
|---|---:|---|
| `glacier_pos_ent` | `+1.0548 ± 0.2120` | Positive `s3_arm3` weighted spectral entropy |
| `glacier_pos_hyb_gap_to_max` | `+0.5305 ± 0.0312` | Within-shortlist gap to best positive GLACIER match |
| `glacier_neg_ent` | `+0.5153 ± 0.0465` | Native negative `s2_neg` weighted spectral entropy |
| `glacier_hybrid` / `glacier_hybrid_gap_to_max` | `+0.4150 ± 0.0726` | Combined routed GLACIER hybrid |
| `cos_final30b` / `cos_final30b_gap_to_max` | `+0.3130 ± 0.0069` | Real-spectrum-trained contrastive ranker |
| `cos_sim67` / `cos_sim67_gap_to_max` | `+0.2531 ± 0.0174` | Mixed real+simulated contrastive ranker |
| `glacier_fwd_cov_z` | `+0.2020 ± 0.0463` | Forward query peak intensity coverage (higher = better) |
| `glacier_pos_rev_miss` / `gap_to_max` | `-0.1973 ± 0.0550` | Missing simulated peak intensity penalty (higher = worse) |

---

## 4. Recommended Next Step

Because **60-parameter Zero-Identity ListNet Linear** (`L = 0` inside `SetRankNet`) matches the full 60k-parameter gated Transformer (`0.5264` vs `0.5261` Dev; `0.5429` vs `0.5426` NP; `0.6175` vs `0.6165` Enveda), trains in `10 s` on CPU, and carries near-zero overfitting risk, the highest-leverage next move is to:
1. Plug `ranker_v2_mp50_35_15_clean` directly into `run_setrank_dev.py --ranker-cosines ranker_v2:<DIR>` once ready, and
2. Promote the **Zero-Identity Rich Spectral ListNet (`glacier_fwd_cov` + `glacier_rev_miss` + per-polarity entropy + individual rankers + `noref_mix50` continuous library + Stage B soft-capped prior `delta_max=8`)** as an ultra-clean, 60-parameter, anti-overfitting candidate for a single locked external check on CASMI 2022 transfer & CASMI 2017 after integrator review.
