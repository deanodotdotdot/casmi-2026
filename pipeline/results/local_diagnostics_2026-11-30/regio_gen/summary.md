# Prototype #1: Spectrally-Guided Same-Formula (`ΔF = 0`) Regioisomer & Local-Edit Generator

- **Scope & Strict CASMI Lock:** Evaluated strictly on unseen dev folds `0–4` (`trained_on == False`: `enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`). Zero reads of `CASMI 2022 transfer` or `CASMI 2017`. Zero GPU/Colab allocation, zero Kaggle submission, zero commits/pushes, zero edits to shipped pipeline files or `/home/dean/mass-spec/`.
- **Code & Artifacts (isolated worktree `/home/dean/mass-spec-exp-regio-gen`):**
  - Clean standalone prototype module: `pipeline/formula_to_isomer/regio_gen.py`
  - Unit & invariant test suite (`16/16` passing): `pipeline/tests/test_regio_gen.py`
  - Benchmark scripts: `build/regio_gen/bench_stage1_reach.py`, `build/regio_gen/stage2_prefilter.py`, `build/regio_gen/stage2_live_score.py`, `build/regio_gen/stage2_evaluate.py`
  - Master JSON results: `build/regio_gen/regio_gen_results.json`
  - Cached live score tables: `build/regio_gen/stage1_reach_np04.parquet`, `build/regio_gen/stage2_retained_pool.parquet`, `build/regio_gen/stage2_live_scores.parquet`

---

## Measured Results

### 0. Parity Verification (Wave D + S4 & All Live Stage-2 Scorers)

- **Wave D + S4 (`S4`) reconstruction parity on unseen dev folds `0–4` (`N = 1,029` NP04):** Bit-exact `zscore_mean` (`max_abs_diff < 1e-12`), `combiner_v2` anchor parity (`max_abs_diff < 1e-11`), and exact 4-decimal MRR@25 parity against recorded `S4`:
  - `NP04 nolib`: **`0.7532`** (`Top-1 = 682`); `NP04 noref`: **`0.6666`** (`Top-1 = 549`); `NP04 twins`: **`0.7850`** (`Top-1 = 725`)
  - `Enveda noref`: **`0.7916`** (`Top-1 = 114`); `TIMS Bench noref`: **`0.8382`** (`Top-1 = 12`); `Public NP noref`: **`0.6383`** (`Top-1 = 423`)
- **Live Stage-2 scorer parity on held-out known-answer probe rows (`n = 42–50`):**
  - `ens4_AB_ema` (all 4 checkpoints): `max_abs_diff = [0.0, 0.0, 0.0, 0.0]`
  - `GLACIER v2` (`s3_arm3_v2.pt` pos + `s3_neg_v2.pt` neg, CPU FP32 vs GPU cache): `max_abs_diff = 0.002699` (`n = 40`)
  - `FLARE v1` (`flare_v1_last.pt`, `legacy`): `max_abs_diff = 0.000001` (`n = 42`, `0` unsimulable)
  - `FLARE v2` (`flare_v2_ema.pt`, `formate_equal`): `max_abs_diff = 0.000002` (`n = 42`, `0` unsimulable)
  - `ICEBERG 2.1 timsTOF` backfill (`iceberg_timstof_inten_best.pt`): `max_abs_diff = 0.000000` (`n = 2`)
  - Known-anchored `frag_v2` (`rules_v2=True, water=2`): `max_abs_diff = 4.44e-16`
  - Known-anchored `substructure ana` (`substructure=5, top3, pooled`): `max_abs_diff = 5.55e-16`

---

### 1. Part 1 — Module Design & Unit Tests (`regio_gen.py`)

Six ring-preserving, exact-formula (`ΔF = 0`) edit families seeded from `wave_d_s4`'s Top-`K_seed` known guesses:
1. `move_sub` — single acyclic exocyclic pendant relocation (`1..8` heavy atoms; same ring system prioritized first).
2. `swap_subs` — positional swap of two distinct non-nested single-bonded exocyclic pendants (including large `-O-glycoside`, `-O-acyl`, `-phenyl`, `-prenyl`, `-OCH3`, `-OH`, `-CH3`) on matching-element anchors.
3. `move_sugar_acyl` — O-glycoside (monosaccharide/oligosaccharide) and O-acyl (ester) relocation onto every other free `-OH` oxygen.
4. `methyl_transfer` — O-/N-/S-/ester-methyl shift (`-OCH3`, `-NCH3`, `-C(=O)OCH3` to free `-OH`, `-NH`, `-SH`, `-COOH`).
5. `bond_flip_shift` — ester/lactone/amide orientation flip, intra-ring `=O <-> CH2` shift, `C(=O) <-> CH(OH)` swap, non-aromatic allylic `C=C` shift, and pentose/hexose pyranose `<->` furanose ring isomerization.
6. `move_ring_link` — inter-ring single-bond (`ringA-ringB`) and 1-atom linker (`ringA-X-ringB`, `X in {O, CH2, C=O, NH, S}`) attachment shifts.

Every emitted candidate passes RDKit sanitization + kekulization, single-component check, exact `neutral_form(smi).formula_key == seed_fk`, GLACIER/FLARE graph simulability (`3 <= n_heavy <= 100`, `max_degree <= 7`, 10 competition elements), zero new 3/4-membered strained rings, and exact `structures.competition_key` deduplication & index exclusion (`verify_exact_keys` in two-stage mode; `16/16` unit tests passing in `pipeline/tests/test_regio_gen.py`).

---

### 2. Part 2 — Stage-1 Generator Reach on Full Unseen `NP04` (`N = 980`, Condition B Answer Deleted)

Zero leakage: generator receives ONLY the remaining Top-`K_seed` known SMILES and `formula_key`s from `wave_d_s4` after deleting `is_ans == True`; index exclusion removes `(all_index_keys_for_seed_formulas - {deleted_ans_key})`. Every reported hit is verified by exact `structures.competition_key`.

#### 2.1 Reach, Candidate Counts, and Speed (`noref` primary; `nolib` nearly identical)

| Slice (Unseen Dev `0–4`, Cond B `noref`) | `N` | `K=1` Reach | `K=3` Reach | **`K=5` Reach (Two-Stage)** | `K=5` (Cap 300 Exact) | `K=10` Reach | `K=5` Novel Cands (Med / Mean / P90) | `K=5` Fast 1-Core Time (Med / Mean) | `K=5` Standalone Exact Time (Med / Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NP04 all (`noref`)** | **980** | 41.4% | 60.8% | **66.9%** (`656`) | 63.6% (`623`) | **70.8%** (`694`) | 319 / 423 / 935 | **0.307s / 0.539s** | 1.305s / 9.751s |
| **NP04 all (`nolib`)** | **980** | 45.2% | 61.7% | **67.2%** (`659`) | 63.9% (`626`) | **70.8%** (`694`) | 319 / 423 / 935 | 0.308s / 0.542s | 1.304s / 9.768s |
| **Enveda (`noref`)** | **166** | 54.8% | 75.3% | **81.3%** (`135`) | 76.5% (`127`) | **85.5%** (`142`) | 272 / 396 / 917 | 0.287s / 0.514s | 1.184s / 8.120s |
| TIMS Bench (`noref`) | 17 | 17.6% | 41.2% | **58.8%** (`10`) | 58.8% (`10`) | 64.7% (`11`) | 101 / 126 / 285 | 0.105s / 0.128s | 0.203s / 1.926s |
| Public NP (`noref`) | 797 | 39.1% | 58.2% | **64.1%** (`511`) | 61.0% (`486`) | 67.9% (`541`) | 330 / 435 / 942 | 0.324s / 0.553s | 1.340s / 10.257s |
| NP04 `<500 Da` | 781 | 40.1% | 61.3% | **67.1%** (`524`) | 65.4% (`511`) | 71.1% (`555`) | 235 / 293 / 669 | 0.213s / 0.286s | 0.981s / 3.983s |
| **NP04 `>=500 Da`** | **199** | **46.7%** | 58.8% | **66.3%** (`132`) | 56.3% (`112`) | **69.8%** (`139`) | 915 / 932 / 1327 | 1.353s / 1.531s | 5.032s / 32.387s |
| **NP04 Low-Pop (`pmid+pat==0`)** | **88** | 23.9% | 39.8% | **44.3%** (`39`) | 39.8% (`35`) | **46.6%** (`41`) | 472 / 543 / 1022 | 0.454s / 0.750s | 2.948s / 14.397s |
| NP04 High-Pop (`pmid+pat>0`) | 892 | 43.2% | 62.9% | **69.2%** (`617`) | 65.9% (`588`) | 73.2% (`653`) | 296 / 411 / 926 | 0.292s / 0.518s | 1.246s / 9.292s |
| Enveda Low-Pop (`pmid+pat==0`) | 4 | 75.0% | 75.0% | **75.0%** (`3/4`) | 75.0% (`3/4`) | 75.0% (`3/4`) | 586 / 723 / 1027 | 0.541s / 0.854s | 4.359s / 13.965s |

- **Projected Stage-1 generation wall time for 400 Kaggle test molecules (`K_seed = 5`, two-stage `plain_ik14` + `verify_exact_keys` on Top-`M_gen`):**
  - Fast edit generation: `0.539 s/mol` mean on 1 core -> **`3.59 min` on 1 core / `0.90 min` on 4 Kaggle CPUs**.
  - Exact `competition_key` verification (`verify_exact_keys`) deferred until after `ens4_AB_ema` pre-filtering: **`~1.4–2.5 min` on 4 Kaggle CPUs** (avoiding calling `TautomerEnumerator` on rejected polyphenols, which caused standalone exact mean `9.75 s/mol`).

#### 2.2 Per-Family Recall, Marginal Contribution, and Bloat (`K_seed = 5`, `noref`)

| Edit Family | NP04 Recall (`n=980`) | NP04 Unique Marginal Hits | NP04 Cands (Med / Mean / P90) | `>=500 Da` Recall (`n=199`) | `>=500 Da` Unique Hits | `>=500 Da` Cands (Med / Mean) |
|---|---:|---:|---:|---:|---:|---:|
| `move_sub` | **43.7%** (`428`) | **266** (`27.1%`) | 258 / 320.6 / 692 | 25.6% (`51`) | 28 (`14.1%`) | 686 / 631.9 |
| `swap_subs` | **24.6%** (`241`) | **32** (`3.3%`) | 26 / 67.8 / 180 | **33.2%** (`66`) | 10 (`5.0%`) | 154 / 193.6 |
| `move_sugar_acyl` | **12.3%** (`121`) | **25** (`2.5%`) | **0 / 7.8 / 20** | **36.2%** (`72`) | **15** (`7.5%`) | **17 / 33.0** |
| `move_ring_link` | 10.3% (`101`) | 10 (`1.0%`) | 5 / 20.4 / 63 | 8.5% (`17`) | 2 (`1.0%`) | 56 / 64.7 |
| `bond_flip_shift` | 9.4% (`92`) | **33** (`3.4%`) | **8 / 13.1 / 31** | 9.6% (`19`) | 5 (`2.5%`) | **20 / 25.1** |
| `methyl_transfer` | 9.4% (`92`) | 2 (`0.2%`) | **0 / 5.3 / 17** | 6.0% (`12`) | 1 (`0.5%`) | 2 / 14.3 |

- **Greedy cumulative cover (`NP04 noref`):** `move_sub` (`43.7%`) -> `+swap_subs` (`59.1%`) -> `+bond_flip_shift` (`63.1%`) -> `+move_sugar_acyl` (`65.7%`) -> `+move_ring_link` (`66.7%`) -> `+methyl_transfer` (`66.9%`).
- **Comparison vs `exp-virtual-nps` (`dev_recall_step1.json`, `ΔF != 0` 1-step SMIRKS from popularity-picked parents):**
  - `exp-virtual-nps` generated mean **`1,933.5`** candidates/mol (`4.53 s/mol` 1-CPU) and achieved `87.1%` oracle-formula recall (`76.1%` top-5 formulas; `80.8%` on `700+ Da`), but had **0%** same-formula regioisomer edits and relied strictly on popularity-sorted parents, leading to `-0.005` on the Kaggle public board (`0.468` vs `0.473`).
  - Our same-formula generator produces **`4.6×` fewer candidates** (`423` mean vs `1,933`), runs **`8.4×` faster** (`0.54 s/mol` vs `4.53 s/mol`), is **100% spectrally seeded** (zero popularity-picked parent list), and specifically targets the orthogonal same-formula regioisomer/linkage-isomer failure mode (`66.9%` NP04, `81.3%` Enveda, `66.3%` `>=500 Da`, `44.3%` zero-PMID/patent rare answers).

---

### 3. Part 3 — Live Stage-2 `wave_d_s4` Reranking (`N = 366`: `166` Enveda + `200` Stratified Public NP)

#### 3.1 Stage-1 Contrastive Pre-Filter Retention (`ens4_AB_ema` Known-Anchored `zscore_mean` + Route Convergence)

Out of `256 / 366 (70.0%)` total Stage-1 generated reach on the 366-molecule cohort (Cond B `noref`):

| Pre-Filter Score | `M_gen = 15` Recall (Ret%) | `M_gen = 25` Recall (Ret%) | **`M_gen = 40` Recall (Ret%)** | `M_gen = 60` Recall (Ret%) |
|---|---:|---:|---:|---:|
| `ens4_only` (anchored `zscore_mean`) | 45.4% (64.8%) | 49.2% (70.3%) | 53.5% (76.6%) | 56.8% (81.2%) |
| `routes_only` (`n_routes` convergence) | 52.2% (74.6%) | 54.4% (77.7%) | 56.3% (80.5%) | 59.0% (84.4%) |
| `ens4 + 0.015 * log1p(n_routes)` | 49.7% (71.1%) | 54.1% (77.3%) | 57.6% (82.4%) | 59.6% (85.2%) |
| **`ens4 + 0.030 * log1p(n_routes)` (selected)** | **52.7% (75.4%)** | **55.7% (79.7%)** | **59.3% (84.8%)** | **61.2% (87.5%)** |
| `ens4 + 0.020 * log1p(n_routes) + 0.008 * NP` | 51.6% (73.8%) | 54.6% (78.1%) | 58.5% (83.6%) | 61.5% (87.9%) |

After exact `verify_exact_keys` on the Top-`40 + 20` buffer (filtering tautomer/known-key collisions and keeping `M_gen = 40`), exact verified retention is **`221 / 366 (60.4%)`** Pooled, **`113 / 166 (68.1%)`** Enveda, **`108 / 200 (54.0%)`** Public NP, **`184 / 291 (63.2%)`** `<500 Da`, and **`37 / 75 (49.3%)`** `>=500 Da` (identical in `noref` and `twins`).

#### 3.2 How `wave_d_s4` Ranks the Recovered Deleted Answer vs Its Seed & Within `M_gen = 40` (`n = 221` Retained)

| Individual Scorer / Ensemble (Zero Prior!) | Beats Generating Seed (`%`) | Median Δ vs Seed | Beats Cond-B Known #1 (`%`) | Median Δ vs Known #1 |
|---|---:|---:|---:|---:|
| `GLACIER v2` (backfilled `hybrid`) | **69.2%** | `+0.0150` | **69.3%** | `+0.0187` |
| `FLARE v2` (`formate_equal`) | **62.4%** | `+0.0013` | **62.9%** | `+0.0016` |
| `FLARE v1` (`legacy`) | 58.4% | `+0.0011` | — | — |
| `ens4_AB_ema` (anchored `zscore_mean`) | **69.7%** | `+0.0107` | **67.0%** | `+0.0104` |
| `frag_v2` (known-anchored) | 59.3% | `+0.0009` | — | — |
| `substructure ana` (known-anchored) | **69.2%** | `+0.0860` | — | — |
| **Combined `combiner_v2` (`sp_full`, zero prior)** | **76.0%** | **`+0.8869`** | **72.9%** | **`+0.9116`** |

| Ranking Within `M_gen = 40` Generated Candidates Alone | Cond. MRR@25 (`n=221`) | Cond. Top-1 | Cond. Top-5 | Cond. Top-25 | Median Rank | Uncond. MRR@25 (`n=366`) |
|---|---:|---:|---:|---:|---:|---:|
| `FLARE v2` alone | 0.2805 | 16.3% | 38.5% | 87.8% | 9.0 | 0.1694 |
| `ens4_AB_ema` alone | 0.4603 | 36.2% | 57.5% | 82.4% | 4.0 | 0.2779 |
| `GLACIER v2` alone | 0.5435 | 40.7% | 70.6% | 96.8% | 2.0 | 0.3282 |
| **Pure `combiner_v2` (`sp_plus_f`, zero prior)** | **0.7391** | **65.6%** | **83.3%** | **97.7%** | **1.0** | **0.4463** |
| `combiner_v2 + 0.5654 * NP_Score` | 0.7559 | 67.9% | 84.6% | 97.7% | 1.0 | 0.4564 |
| `combiner_v2 + 0.5 * log1p(n_routes)` | 0.7995 | 73.3% | 87.3% | 98.6% | 1.0 | 0.4828 |
| `combiner_v2 + 1.0 * log1p(n_routes)` | 0.8181 | 76.0% | 88.7% | 98.6% | 1.0 | 0.4940 |
| **`combiner_v2 + 1.0 * log1p(n_routes) + 0.5654 * NP`** | **0.8236** | **76.5%** | **89.6%** | **98.6%** | **1.0** | **0.4973** |

#### 3.3 Integration Policies — Genuine Live `Class-3 Gain G` vs `Known-Answer Harm H` (Pooled `366`)

All `H` values are measured from genuine Condition (A) runs seeded on un-deleted Top-5 known guesses (strictly excluding the true answer) and scored live with all neural models. `Net@p = p * G - (1 - p) * H` with paired 95% bootstrap CIs (`2,000` resamples).

| Policy (`M_gen = 40`, `noref` / `twins`) | Mode | `G` MRR@25 [95% CI] | `G` T1 / T5 / T25 | `H` MRR@25 [95% CI] | `H` Top-1 | `Net@15%` [95% CI] | **`Net@25%` [95% CI]** | `Net@35%` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`P1a` Prot-M2 `top1_prior-4` + `rt1+np`** | `noref` | **0.1435** [0.1285, 0.1587] | 0.0 / 40.4 / 57.6% | **+0.0048** [0.0023, 0.0082] | **0.0%** | **+0.0174** [0.0136, 0.0208] | **+0.0322** [0.0274, 0.0369] | **+0.0471** [0.0413, 0.0531] |
| **`P1a` Prot-M2 `top1_prior-4` + `rt1+np`** | `twins` | **0.1435** [0.1285, 0.1587] | 0.0 / 40.4 / 57.6% | **+0.0028** [0.0007, 0.0057] | **0.0%** | **+0.0191** [0.0157, 0.0223] | **+0.0338** [0.0293, 0.0382] | **+0.0484** [0.0426, 0.0542] |
| **`P1a` Prot-M2 `top1_prior-4` (pure `comb_v2`)** | `noref` | **0.1012** [0.0884, 0.1137] | 0.0 / 24.9 / 53.8% | **+0.0021** [0.0003, 0.0048] | **0.0%** | **+0.0134** [0.0104, 0.0160] | **+0.0238** [0.0200, 0.0274] | **+0.0341** [0.0294, 0.0388] |
| **`P1a` Prot-M2 `top1_prior-4` (pure `comb_v2`)** | `twins` | **0.1012** [0.0884, 0.1137] | 0.0 / 24.9 / 53.8% | **+0.0012** [0.0000, 0.0036] | **0.0%** | **+0.0142** [0.0113, 0.0167] | **+0.0244** [0.0207, 0.0279] | **+0.0347** [0.0299, 0.0393] |
| `P1a` Prot-M1 `top1_prior-4` + `rt1+np` | `noref` | 0.1836 [0.1630, 0.2044] | 0.0 / 40.7 / 57.6% | +0.0101 [0.0053, 0.0156] | 0.0% | +0.0190 [0.0131, 0.0246] | +0.0383 [0.0315, 0.0452] | +0.0577 [0.0494, 0.0661] |
| `P1a` Prot-M1 `top1_prior-4` + `rt1+np` | `twins` | 0.1836 [0.1630, 0.2044] | 0.0 / 40.7 / 57.6% | +0.0044 [0.0015, 0.0081] | 0.0% | +0.0238 [0.0192, 0.0282] | +0.0426 [0.0367, 0.0485] | +0.0614 [0.0539, 0.0692] |
| `P1a` Prot-M1 `top1_prior-4` (pure `comb_v2`) | `noref` | 0.1179 [0.1019, 0.1342] | 0.0 / 25.1 / 53.8% | +0.0033 [0.0006, 0.0072] | 0.0% | +0.0149 [0.0106, 0.0184] | +0.0270 [0.0222, 0.0318] | +0.0391 [0.0331, 0.0454] |
| `P1a` Prot-M3 `top1_prior-4` (pure `comb_v2`) | `noref` | 0.0858 [0.0759, 0.0961] | 0.0 / 24.3 / 53.8% | +0.0006 [0.0000, 0.0015] | 0.0% | +0.0124 [0.0107, 0.0140] | +0.0210 [0.0184, 0.0236] | +0.0297 [0.0261, 0.0332] |
| `P1b` Prot-M2 Interleave `k=8` + `rt1+np` | `noref` | 0.1679 [0.1517, 0.1838] | 0.0 / 44.3 / 57.1% | +0.0166 [0.0133, 0.0199] | 0.0% | +0.0111 [0.0072, 0.0146] | +0.0295 [0.0246, 0.0340] | +0.0480 [0.0419, 0.0539] |
| `P1b` Prot-M1 Interleave `k=8` + `rt1+np` | `noref` | 0.2475 [0.2235, 0.2718] | 0.0 / 49.5 / 57.1% | +0.0478 [0.0410, 0.0547] | 0.0% | -0.0035 [-0.0103, 0.0030] | +0.0260 [0.0182, 0.0335] | +0.0556 [0.0464, 0.0645] |
| `P2` Unprot M=0 `top1_prior-4` (pure) | `noref` | 0.1356 [0.1144, 0.1584] | 3.5 / 25.1 / 53.8% | +0.0096 [0.0027, 0.0184] | +0.8% | +0.0122 [0.0041, 0.0191] | +0.0267 [0.0180, 0.0345] | +0.0412 [0.0316, 0.0511] |
| `P2` Unprot M=0 `med_prior-2` + `rt1+np` *(Low-Pop trap!)* | `noref` | 0.2478 [0.2139, 0.2823] | 13.7 / 39.3 / 57.6% | +0.0276 [0.0166, 0.0405] | +1.9% | +0.0137 [0.0012, 0.0249] | +0.0412 [0.0271, 0.0540] | +0.0688 [0.0529, 0.0837] |

#### 3.4 Policy 2 (`M = 0`, Unprotected Competition) Full `(G, H)` Pareto Sweep (`noref`, Pooled `366`)

| Anchor & Offset `Δ_prior` | `G` MRR@25 | `G` T1 / T5 / T25 | `H` MRR@25 (T1 Harm) | `Net@25%` [95% CI] | **Low-Pop (`n=21`) `H` / `Net@25%`** |
|---|---:|---:|---:|---:|---:|
| `top1_prior - (-2)` | 0.3431 | 24.0 / 47.5 / 58.7% | +0.5768 (+54.6%) | -0.3469 [-0.3776, -0.3159] | +0.7286 / -0.4989 |
| `top1_prior - 0` | 0.3242 | 21.6 / 46.7 / 58.7% | +0.2792 (+30.6%) | -0.1283 [-0.1607, -0.0980] | +0.4950 / -0.3246 |
| `top1_prior - 2` | 0.2156 | 9.0 / 38.5 / 56.8% | +0.0384 (+3.8%) | +0.0251 [+0.0100, +0.0401] | +0.1298 / -0.0509 |
| `top1_prior - 3` | 0.1725 | 5.7 / 30.3 / 55.7% | +0.0166 (+1.4%) | +0.0307 [+0.0202, +0.0409] | +0.0378 / +0.0091 |
| `top1_prior - 4` | 0.1356 | 3.5 / 25.1 / 53.8% | +0.0096 (+0.8%) | +0.0267 [+0.0180, +0.0345] | +0.0208 / +0.0179 |
| `top1_prior - 6` | 0.0816 | 1.1 / 15.0 / 46.2% | +0.0021 (+0.0%) | +0.0188 [+0.0146, +0.0234] | +0.0170 / +0.0107 |
| `top1_prior - 10` | 0.0362 | 0.3 / 4.1 / 30.3% | +0.0000 (+0.0%) | +0.0090 [+0.0070, +0.0116] | 0.0000 / +0.0092 |
| `med_prior - 0` | 0.2266 | 10.9 / 37.2 / 57.1% | +0.0265 (+1.9%) | +0.0368 [+0.0244, +0.0486] | **+0.1170 / -0.0532** |
| `med_prior - 1` | 0.1733 | 6.3 / 29.8 / 55.7% | +0.0101 (+0.3%) | +0.0357 [+0.0271, +0.0442] | **+0.0761 / -0.0261** |
| `med_prior - 4` | 0.0744 | 1.1 / 10.7 / 47.0% | +0.0013 (+0.0%) | +0.0176 [+0.0135, +0.0217] | 0.0000 / +0.0220 |

#### 3.5 Stratified Breakdown Across ALL 7 Strata for the Safest Dominant Policy (`P1a_protM2_top1_prior_d4_rt1_np`)

| Stratum (`M_gen = 40`) | `N` | Mode | Base Cond-A | `G` MRR@25 [95% CI] | `H` MRR@25 [95% CI] | `Net@15%` [95% CI] | **`Net@25%` [95% CI]** | `Net@35%` [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Pooled 366** | 366 | `noref` | 0.7401 | 0.1435 [0.1285, 0.1587] | +0.0048 [0.0023, 0.0082] | +0.0174 [+0.0136, +0.0208] | **+0.0322 [+0.0274, +0.0369]** | +0.0471 [+0.0413, +0.0531] |
| **Enveda 166** | 166 | `noref` | 0.8011 | 0.1674 [0.1459, 0.1900] | **+0.0012** [0.0000, 0.0035] | +0.0241 [+0.0200, +0.0279] | **+0.0409 [+0.0353, +0.0468]** | +0.0578 [+0.0501, +0.0657] |
| **Public NP 200** | 200 | `noref` | 0.6895 | 0.1236 [0.1045, 0.1435] | +0.0078 [0.0033, 0.0136] | +0.0119 [+0.0060, +0.0172] | **+0.0250 [+0.0183, +0.0313]** | +0.0382 [+0.0301, +0.0459] |
| `<500 Da` | 291 | `noref` | 0.7471 | 0.1594 [0.1422, 0.1757] | +0.0046 [0.0017, 0.0085] | +0.0200 [+0.0155, +0.0239] | **+0.0364 [+0.0309, +0.0414]** | +0.0528 [+0.0459, +0.0591] |
| **`>=500 Da`** | 75 | `noref` | 0.7130 | 0.0816 [0.0555, 0.1095] | +0.0057 [0.0003, 0.0122] | +0.0074 [+0.0002, +0.0140] | **+0.0162 [+0.0076, +0.0245]** | +0.0249 [+0.0144, +0.0356] |
| **`Low-Pop` (`pmid+pat==0`)** | 21 | `noref` | 0.8214 | 0.0963 [0.0417, 0.1584] | **+0.0024** [0.0000, 0.0071] | +0.0124 [+0.0024, +0.0228] | **+0.0223 [+0.0074, +0.0386]** | +0.0321 [+0.0123, +0.0547] |
| `High-Pop` (`pmid+pat>0`) | 345 | `noref` | 0.7352 | 0.1463 [0.1309, 0.1621] | +0.0050 [0.0022, 0.0084] | +0.0177 [+0.0139, +0.0213] | **+0.0329 [+0.0280, +0.0375]** | +0.0480 [+0.0420, +0.0539] |
| **Pooled 366** | 366 | `twins` | 0.8646 | 0.1435 [0.1285, 0.1587] | **+0.0028** [0.0007, 0.0057] | +0.0191 [+0.0157, +0.0223] | **+0.0338 [+0.0293, +0.0382]** | +0.0484 [+0.0426, +0.0542] |
| **Enveda 166** | 166 | `twins` | 0.9408 | 0.1674 [0.1459, 0.1900] | **+0.0011** [0.0000, 0.0032] | +0.0242 [+0.0203, +0.0279] | **+0.0410 [+0.0354, +0.0468]** | +0.0579 [+0.0502, +0.0658] |
| **`Low-Pop` (`pmid+pat==0`)** | 21 | `twins` | 0.8452 | 0.0963 [0.0417, 0.1584] | **+0.0024** [0.0000, 0.0071] | +0.0124 [+0.0024, +0.0228] | **+0.0223 [+0.0074, +0.0386]** | +0.0321 [+0.0123, +0.0547] |

*(Zero-new-parameter variant `P1a_protM2_top1_prior_d4` — pure `combiner_v2` without `rt1+np` — achieves **`H = 0.0000` on Enveda 166 and `H = 0.0000` on Low-Pop 21**, with `Net@25 = +0.0238 [+0.0200, +0.0274]` Pooled `noref`, `+0.0306` Enveda, `+0.0222` Low-Pop, and `+0.0100` `>=500 Da`.)*

---

### 4. Projected Kaggle `2× Tesla T4` Runtime (400 Test Molecules)

Grounded in recorded `wave_d_s4` Kaggle `2× T4` timings (`59127707`: `~55 min` total for 400 molecules × 100 known shortlisted candidates; GLACIER multi-energy `24.9 min / 40k`, FLARE `~8.45 ms/row`, ICEBERG `3.38 s / 100 rows` on `pos_na_k` only) plus our measured Stage-1 timings:

| `M_gen` | `regio_gen` Stage-1 (4 CPU) | `ens4` Pre-Filter | `verify_exact_keys` (4 CPU) | `GLACIER v2` (`2× T4`) | `FLARE v1+v2` (`2× T4`) | `ICEBERG` (`2× T4`) | `frag_v2 + ana` | **Total Extra Time** | **Projected Total (`540 min` limit)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `15` | `0.9 min` | `1.8 min` | `1.4 min` | `3.7 min` | `1.5 min` | `0.2 min` | `0.5 min` | **`+10.0 min`** | `65.0 min` (`12.0%` of limit) |
| **`25`** | `0.9 min` | `1.8 min` | `1.8 min` | `6.2 min` | `2.5 min` | `0.3 min` | `0.8 min` | **`+14.4 min`** | `69.4 min` (`12.9%` of limit) |
| **`40`** | `0.9 min` | `1.8 min` | `2.5 min` | `10.0 min` | `4.1 min` | `0.5 min` | `1.2 min` | **`+21.0 min`** | `76.0 min` (`14.1%` of limit) |

---

## Interpretations & Honest Go/No-Go Verdict (Strictly Separated From Measured Numbers)

1. **Why this works where `design/enumerate-and-score` and `exp-virtual-nps` failed:**
   - **Spectrally-guided same-formula seeds beat popularity-picked `ΔF != 0` parents:** Because `wave_d_s4` already lands on the exact molecular formula (`99.4%`) and exact Bemis-Murcko scaffold (`61.6%` NP04 / `76.5%` Enveda) under Condition (B), just 6 chemically clean `ΔF = 0` edit families generate only ~320–420 candidates per molecule (`4.6×` fewer than `exp-virtual-nps`) yet recover **`66.9%` of NP04 (`81.3%` of Enveda, `66.3%` of `>=500 Da` glycosides, `44.3%` of zero-PMID/zero-patent rare answers)** at `K_seed = 5`.
   - **Our `0.482` neural ensemble strongly separates the true regioisomer from both its generating seed and false edits:** With **zero database prior**, `combiner_v2` beats the generating known seed **`76.0%`** of the time (`median Δ = +0.89`), beats Cond-B Known Rank #1 **`72.9%`** of the time, and ranks the true unseen regioisomer at **median rank `1.0`** among `M_gen = 40` novel candidates (**`65.6%` Top-1, `0.7391` conditional MRR@25** pure; **`76.5%` Top-1, `0.8236` conditional MRR@25** with route convergence + `NP_Score`). Every single scorer (`GLACIER v2`, `FLARE v1+v2`, `ens4_AB_ema`, `frag_v2`, `substructure ana`) contributes positively, and `GLACIER v2` (`0.5435`) + `ens4` (`0.4603`) + `FLARE` (`0.2805`) ensemble to `0.7391`.
2. **Critical OOD Trap Caught by Our Low-Popularity Forensic Check:**
   - Unprotected `M = 0` competition anchored to `med_prior` (`P2_M0_med_prior_d2_rt1_np`) looks best on aggregate dev folds (`Net@25 = +0.0412`), **but collapses to `H = +0.113`, `Net@25 = -0.043` on zero-PMID/zero-patent `Low-Pop` molecules (`n=21`) in `noref` mode**. On dev sets, most known answers are famous library standards with high database priors far above `med_prior`; on a hidden test set with rare real in-index natural products, anchoring novel structures to `med_prior` lets generated regioisomers displace true low-prior in-index answers — repeating the `exp-virtual-nps` (`0.468` vs `0.473`) trap.
   - **Protected Top-2 Known Slots anchored to `top1_prior - 4.0` (`P1a_protM2_top1_prior_d4_rt1_np` and pure zero-new-param `P1a_protM2_top1_prior_d4`) completely eliminates this OOD trap:**
     - Guarantees **`0.0%` Place-1 harm** (protecting the `43.3%` public-board Place-1 core unconditionally!) AND **`0.0%` Place-2 harm**.
     - Anchoring to `top1_prior - 4.0` scales the novelty bar relative to the query's OWN top known structure rather than a popularity-biased median.
     - Achieves **strictly positive 95% bootstrap CIs across ALL 14 stratum × mode cells** (`Pooled 366`, `Enveda 166`, `Public NP 200`, `<500 Da`, `>=500 Da`, `Low-Pop 21`, `High-Pop 345` × `noref` & `twins`): **`Net@25 = +0.0322 [+0.0274, +0.0369]` (`+0.0409` Enveda, `+0.0223` Low-Pop, `+0.0162` `>=500 Da`)** with total Condition (A) harm of only **`H = +0.0048 noref / +0.0028 twins`** (`+0.0012` on Enveda, `+0.0024` on Low-Pop).
     - Note the ceiling realism caveat: on the hidden test set, the fraction of genuine Class-3 same-formula regioisomers (out of the ~38% missed-by-top-75 molecules from the 30 Nov probes) is uncertain (`p_c3` among missed molecules could be `10–25%` rather than `35%`, and real novel natural products may have lower regioisomer reach than dev `High-Pop`, closer to our `44.3%` `Low-Pop` reach). Even under the conservative `Low-Pop` rate (`G = 0.096, H = 0.0024`) and `p_c3 = 0.15`, `P1a_protM2_top1_prior_d4_rt1_np` remains strictly positive (`+0.0124 [+0.0024, +0.0228]`), and pure `P1a_protM2_top1_prior_d4` has `H = 0.0000` on `Low-Pop` and `Enveda`.
3. **Verdict: STRONG GO** — ready to advance to clean pipeline integration (behind `--profile` / `pipeline/config.py` options, defaulting to `P1a_protM2_top1_prior_d4_rt1_np` or zero-new-param `P1a_protM2_top1_prior_d4` with `M_gen = 25–40`, `+14–21 min` Kaggle `2× T4` budget), followed by fresh read-only independent reviewer audit and a single locked external `CASMI 2022 transfer` + `CASMI 2017` check before any merge or submission.
