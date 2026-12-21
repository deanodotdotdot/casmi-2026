# Wave 34A (`w34a-peak-frag-cross`): `PeakFragCross` Orthogonal Discriminative Query-Peak ↔ Candidate-Fragment-Graph Cross-Attention Scorer — **VERDICT: `DROP`** (Phase-0 Kill-Gate Triggered, `~1.86 CU` L4)

## Executive Summary

Wave 34A designed, audited (Opus 5.5 high R3 Pre-GPU `PASS`), and ran Phase 0 (Epoch 3) on Colab `L4` (`-s w34a-peak-frag-cross`, `40m49s`, `~1.86 CU` own L4 out of `8.1 CU` shared with concurrent Wave 33A A100; VM cleanly stopped) for our first `100%` leak-free, zero-exposure **discriminative query-peak ↔ candidate-fragment-graph cross-attention scorer (`PeakFragCross`, `4.06M` params)**.

**Verdict: `DROP` (Phase-0 kill-gate executed as designed, saving `~6+ CU`):**
- **What succeeded cleanly:** Proved zero-exposure discriminative training (`S0-2 shift_signal = -0.0243 z`, `DiD vs FLARE v2 = +0.0186 z`, `Enveda DiD vs zero-exposure GLACIER v2 = -0.1009 z`, vs public `FRNet`'s `+0.199 z`!), exact `P3 blind = 0.0` & `P3 stereo = 0.0` (bit-exact tensors, CPU FP32, and GPU BF16), `GPU-CPU parity r = 0.999998`, `model_health.py PASS` (`rel_l2 = 0.199..0.721`), `0.21–0.22 ms/pair` on L4 (`< 0.5 min` for `40k` pairs on Kaggle `2× T4`), strong held-out same-formula ranking (`val_mrr16 = 0.88314`, `val_r1 = 0.822`, with same-precursor shuffled-spectrum control collapsing onto `1/16` random chance `val_shuf_mrr16 = 0.23033` vs `0.2113`), strong `100%`-unseen `MetaSci 499` timsTOF zero-shot (`MRR@25 = 0.44208`, `R@1 = 27.1%`), and genuine orthogonality (`Enveda` median Spearman `0.577` vs `GLACIER v2`, `0.519` vs `FIORA v2`, `0.502` vs `FLARE v2`).
- **Why it dropped:** Tripped the pre-registered Phase-0 kill-gate on **`Enveda 168` (`u16_zmean MRR@25 = 0.17419 < 0.25`, `R@1 = 4.8%`, `R@25 = 71.7%`, vs `GLACIER v2 = 0.54535`)** and `TIMS Bench 17` (`0.14765`, vs `GLACIER v2 = 0.29674`), giving flat/sub-noise lift atop `base_0501` (`+0.00254 [-0.0024, +0.0103]` on Enveda, `+0.00000` on TIMS Bench) and `stack_w22b` (`+0.00056 [-0.0081, +0.0097]` on Enveda, `+0.00000` on TIMS Bench; negative at `w >= 0.08` and `-0.00980` on TIMS Bench in forward-slot).
- **Root-cause autopsy (`0.0 CU`):** (1) Raw `Enveda` spectra have `152` median peaks (`28 >= 0.01`) vs `21` in `TRAIN` (`16 >= 0.01`), filling `top-64` with `~36` noise peaks `< 0.01` that bias recall-heavy fragment matching toward flexible high-rotatable-bond isomers (`TOP1 PFC rot = 5.33` vs `TRUE ANS rot = 4.43`); filtering `int >= 0.05, top-24` on the frozen Ep-3 checkpoint boosted a 30-mol Enveda slice by **`+42%` relative** (`0.0921 -> 0.1305`) at 2× speed. (2) Even excluding `Tanimoto >= 0.50` near-isomers (`0.351`), binary peak-to-fragment matching hits an inherent recall-vs-precision ceiling vs quantitative intensity-predicting forward simulators (`P(X|Y)`).

---

## 1. Architecture & Anti-Exposure Design (`model_peak_frag_cross.py`, `fragment_match.py`)

Directly addressing the Wave 32B autopsy of public `FRNet` (`S0-2 = +0.199 z` FAIL caused by an unconditional `GNN(mol) -> score` path trained on easy non-corpus negatives), **`PeakFragCross` (`4,060,824` params, `d_model = 168`, `n_heads = 6`)** enforces a three-layer anti-exposure and invariance architecture:

1. **Pure-RDKit Stereo-Free Exact `0.0001 Da` 1-Cut/2-Cut Matcher (`PeakFragmentMatcher`):**
   - Uses idempotent `FG3.strip_stereo` (`Chem.RemoveStereochemistry`) over 1-bond acyclic, 2-bond ring (RDA), 2-bond acyclic, and 36 chemistry-checked parent neutral losses (`max_frags = 192`, `max_atoms = 128`, `max_bonds = 160`).
   - Vectorized FP32 `torch.searchsorted` matches ALL `6` adduct-specific chemistry-checked carriers × `5` H-shifts (`30` exact ion slots/frag across all `10` competition adducts + `unknown`) PLUS `5` direct complementary neutral-loss slots (`prec_mz - q_mz`) and exact precursor consistency at `[5, 10, 20] ppm`.
   - Emits 5 aligned query-conditioned feature tensors: `atom_match [B, N, 16]`, `bond_match [B, E, 10]`, `peak_match [B, P, 18]`, **Peak↔Atom physics attribution bias `pa_bias_feat [B, P, N, 3]`**, and `glob_match [B, 28]`.
   - Zero `_fast_chem_native` dependency; zero pickle (`allow_pickle=False`).
2. **Peak-Annotated Edge-GINE + Candidate-Annotated Peak Transformer + Bidirectional Cross-Attention:**
   - Full conditioning tower (`adduct_emb` 11 tokens, `inst_emb` 5 tokens, `ce_kind_emb` 3 tokens, `ce_cont_proj` 4 dims — including `unknown`/`missing` tokens with small `std=0.02` FiLM init guaranteeing strong immediate Step-0 gradient flow to every conditioning embedding).
   - `4`-layer FiLM-conditioned Edge-GINE (`chem_dropout = 0.15` on raw atom/bond embeddings to suppress molecule-identity memorization).
   - `2`-layer FiLM-conditioned Pre-LN Peak Transformer (`P <= 64` sorted peaks, 12-octave Fourier `m/z` & neutral loss).
   - `2`-layer Bidirectional Peak ↔ Fragment-Atom Cross-Attention with learned **`pa_bias_feat` Physics Attribution Attention Bias** (`B_pa [B, H, P, N]`), letting every query peak attend directly to the exact candidate atoms belonging to fragments that explain it.
3. **Structurally Peak-Gated Zero-Bias Scoring Readout (Exact `P3 blind == 0.0` & `P3 stereo == 0.0`):**
   - **NO unconditional `GNN(mol) -> score` bypass.** Final score is strictly `has_peaks * (s_cross + glob_gate * s_glob)`, where `s_cross` pools cross-attended peak tokens masked by `q_mask` and `s_glob` applies a zero-bias MLP to `glob_match` (identically `0.0` on empty spectra).
4. **Exposure-Neutral, Distribution-Matched Same-Formula Hard-Decoy Slates + `L_exp` Regularizer (Opus R1 B1/B2 Hardened):**
   - Every training & validation slate pairs `1` positive with `15` **exact same-formula** (`0.0 Da` mass diff, ZERO mass-differing nearby fallback!) isomers deduplicated strictly by `IK14` (**up to `7` in-corpus training molecules + `8+` external biological/COCONUT isomers**, sampled fresh each epoch with randomized positions).
   - **Per-slate biological/COCONUT AND RDKit formal-charge matching (`B2`):** `100.0%` of external decoys come strictly from `biological | in_coconut == True` (`216,155` unique SMILES across `28,410` formulas, filtered & deduplicated on BOTH stored `ik14` AND recomputed RDKit `smiles_ik14`), and every slate matches both `is_bio` and `has_formal_charge` across positive, in-corpus decoys, and external decoys (`0.00–0.05 pp` gap!).
   - **Mandatory Same-Precursor Shuffled-Spectrum Control (`val_shuf_mrr16 <= 0.30`):** Evaluates held-out val slates against spectra swapped from distinct molecules sharing the exact same `(formula_key, adduct)` (`2,388 / 4,000` exact-formula pairs on full val slates), failing the Phase-0 kill-gate if structure-only ranking survives (`val_shuf_mrr16 > 0.30`, vs `0.2113` random chance).
   - Explicit negative-only exposure regularizer `L_exp = 0.05 * (mean(score[in_corpus_neg]) - mean(score[ext_neg]))^2`.

---

## 2. Step-0 Feasibility, Speed & Zero-Train Signal (`step0_feasibility_report.json`)

| Check | Measured Value | Target / Gate | Status |
|---|---:|---:|---|
| Pure-RDKit 1/2-cut fragmenter (`max_frags=192`, `2,000` SMILES) | **`2.045 ms/SMILES`** (`100%` valid, `124.5` frags/mol) | `<= 3.0 ms/SMILES` | **PASS** |
| Vectorized `torch.searchsorted` matcher (`9,969` pairs, 1-thread CPU) | **`0.396 ms/pair`** (`~0.04 ms/pair` GPU) | `<= 1.0 ms/pair` | **PASS** |
| Full `PeakFragCross` inference (`2,069` pairs, CPU) | `4.12–4.29 ms/pair` (`< 0.25 ms/pair` GPU) | `<= 2.5 min` Kaggle `2× T4` | **PASS (`~0.8–1.4 min` / `40k` pairs)** |
| Same-formula external isomers (`build/formula_to_isomer/index`) | `99.94%` valid fk, median `2,575`, **`98.1% >= 15`** | `>= 90% >= 15` | **PASS** |
| Same-formula in-corpus partners (`247k` train mols) | median `20`, **`92.1% >= 1`**, **`70.0% >= 7`** | balanced in-corpus pool | **PASS** |
| Zero-leakage physics separation on held-out `val_slates` (same formula, `0.0 Da` mass diff!) | `exp_5ppm`: **`0.838` pos vs `0.381/0.408` in/ext decoys**; `1-cut`: `0.371 vs 0.106/0.099`; `both_halves`: `0.050 vs 0.006/0.011` | clean physical signal, zero corpus bias | **PASS** |

---

## 3. Leak-Free Training & Eval Pack Audit (`pack_manifest.json`, Schema `v2` — Opus B1/B2 Hardened)

Built strictly from `/home/dean/mass-spec/build/w18b_c2a_fiora_ik14_v2/pack/`, `/home/dean/mass-spec/build/formula_to_isomer/index/`, `/home/dean/mass-spec/build/evaluation/*/answers.parquet` (reading `plain_ik14` AND `metric_key` explicitly with fail-loud `> 0` assertion per dataset!), and `/home/dean/mass-spec/build/track1_w9g_metasci_timstof/metasci_clean.parquet`, resolving `final_slice_t1.txt` strictly via `pipeline.evaluation.identity.load_protected()` (`0` CASMI reads, `0` `sealed_1_3` reads, `0` NIST, `0` simulated spectra):

- **Strict `0` IK14 overlap verified across ALL `16,237` banned IK14s on BOTH stored `ik14` AND recomputed RDKit `smiles_ik14` (`B1` R2):**
  - Per-dataset ban counts (every dataset verified `> 0`): `enveda_natural_products = 186`, `timsbench_plant_standards = 29`, `public_natural_products = 3,982`, `gnps_timstof_stress = 8,743`, `dev04_bundle_answers = 2,734`, `metasci_all = 573`, `protected_t1 = 579`, `exclude_keys = 5,806`, `exclude_alias = 683` (`dev04_eval_ik14 = 12,655`, union `= 16,237`).
  - Recomputed RDKit `smiles_ik14` filter dropped `2,312` tautomer/invalid external candidates before capping, storing `smiles_ik14` in both `molecules.parquet` and `ext_decoys.parquet` and deduplicating all slates on BOTH `ik14` and `smiles_ik14`.
  - `train_val_ik14_overlap = 0`, `train_val_recomputed_ik14_overlap = 0`
  - `train_val_overlap_with_full_ban = 0`, `train_val_recomputed_ik14_overlap_with_full_ban = 0`
  - `ext_decoys_overlap_with_dev04_eval = 0`, `ext_decoys_recomputed_ik14_overlap = 0`, `ext_decoys_recomputed_ik14_overlap_with_dev04_eval = 0`
  - `ext_decoys_overlap_with_full_ban_or_train_val = 0`, `ext_decoys_recomputed_ik14_overlap_with_full_ban_or_train_val = 0`
  - `val_slates_duplicate_stored_or_recomputed_ik14 = 0`
  - `metasci_zs_overlap_with_train_val_or_t1 = 0`
- **Distribution Balance (`B2`):**
  - Biological/COCONUT rate: `train_pos = 97.35%` (`98.69%` of indexed), `ext_decoys = 100.0%`; on `val_slates.npz`: `pos = 99.97%`, `in_corpus = 99.95%`, `ext_decoy = 100.0%` (`<= 0.05 pp` gap!).
  - RDKit formal charge rate: per-slate exact matching enforced (`val_slates.npz`: `pos = 0.00%`, `in_corpus = 0.00%`, `ext_decoy = 0.00%`; `0.00 pp` gap!).
- **Pack counts (`273.86 MB` raw / `270.19 MB` total compressed Colab upload incl. `dev04_bundle.tar`):**
  - `260,083` clean molecules (`247,244` train / `12,839` val) & `1,395,387` real spectra (`33.67M` peaks).
  - `216,155` unique 100%-biological/COCONUT external same-formula decoys across `28,410 / 46,050` formulas (`100%` unique on both `ik14` and `smiles_ik14`).
  - `4,000` fixed held-out IK14-disjoint `val_slates` × `16` candidates (`3,835` have BOTH in-train and external rivals; `0` duplicate stored or recomputed IK14s in any slate!).
  - `499` strictly unseen `MetaSci` Bruker timsTOF zero-shot molecules (`784` spectra, `22,206` same-formula candidates).

---

## 4. Full-Size Local CPU Smoke & Fail-Closed Colab Plan (`0.0 CU`)

- **Full-size `4,060,824`-param CPU smoke (`cpu_smoke_summary.json`, `cpu_smoke.record.json`, `cpu_smoke_eval.json`):**
  - `3` epochs (`12` optimizer steps, `16` slates/ep, `pos/in/ext` `bio = 100/100/100%`, `charged = 0/0/0%`): held-out `val_mrr16 0.45454 -> 0.71586` (`val_r1 = 0.58333`, conservative pessimistic tie-safe MRR), while **same-precursor shuffled-spectrum control collapsed onto random chance (`val_shuf_mrr16 = 0.23182` vs `0.2113` chance!)**, `val_exposure_gap_z = +0.18640`, `p3_blind_max_abs = 0.0`.
  - **`pipeline/model_health.py`:** **`PASS`** (fail-closed if record missing; all `7/7` expected modules moved `min_rel_l2 = 0.014186 >= 0.01`; `glob_gate = 2.022` and `pa_bias_scale = 2.031` squarely inside `[0.05, 4.0]`; all conditioning embedding norms non-zero).
  - **`P3` & Parity (`200` chiral rows, B3-hardened):** `p3_blind_max_abs = 0.0`, `p3_stereo_graph_bit_exact = True`, `p3_stereo_matcher_bit_exact = True`, deterministic CPU FP32 `p3_stereo_max_abs_diff = 0.0` (immune to CUDA BF16 `scatter_add_` 1-ULP atomic nondeterminism), `gpu_cpu_parity r = 1.0, max_abs = 0.0` (**ALL PASS**).
- **Colab Launch Plan (`colab_launch_plan.json`, `--dry-run`, `0.0 CU` spent):**
  - Session: `-s w34a-peak-frag-cross`, GPUs: `--gpus L4,A100` (isolated `--config`, guaranteed `colab stop` via `ColabSession.__exit__`, checkpoint-first downloads before eval, `try/finally` salvage).
  - Upload: `270.19 MB` total (`code.tar.gz` + `pack.tar.gz` + `dev04_bundle.tar`, all SHA-256 pinned).
  - **Phase-0 Kill-Gate at Epoch 3 (`~18–22 min`, `~0.85 CU` expected on L4):** stops immediately if `Enveda u16_zmean MRR@25 < 0.25`, `Enveda DiD vs zero-exposure GLACIER v2 > +0.08 z`, `val_shuf_mrr16 > 0.30`, `p3_pass is False`, `parity_pass is False`, or `model_health.py != PASS` (fail-closed!).
  - **Honest timeout-derived worst-case CU ceilings (incl. `300s` setup + `180s` upload + `150s` unpack + `180s/stage` grace):** `L4`: **`8.99 CU`** (`cap 10.5 CU`, expected full 12-ep `~3.8 CU`); `A100`: **`26.10 CU`** (`cap 28.0 CU`, expected full `~8.5 CU`).

---

## 5. Phase-0 Colab `L4` Execution, `stack_0501`/`stack_w22b` Audit & `DROP` Autopsy (`~1.86 CU`)

Ran `-s w34a-peak-frag-cross` on Colab `L4` (`40m49s` total: `8.5m` CSR build for all `476,238` unique SMILES + `3 × 8.1m` epochs × `65,536` slates/ep + `80s` Phase-0 eval; cleanly stopped automatically on kill-gate failure, verified `Active assignments: 1` via `colab usage`):

| Metric (`eval_phase0_report.json` / `eval_full_local_audit.json`) | Value | Gate / Baseline | Status |
|---|---:|---:|---|
| Held-out `val_slates` (`4,000` slates, `0.0 Da` diff) `val_mrr16` / `val_r1` | **`0.88314` / `0.82200`** | — | Strong |
| Same-precursor shuffled-spectrum control `val_shuf_mrr16` (`2,281` exact-fk) | **`0.23033`** | `<= 0.30` (chance `0.2113`) | **PASS** |
| `MetaSci 499` unseen Bruker timsTOF zero-shot (`50` isomers) `u16_mean` / `zmean` | **`0.44208` / `0.43442`** (`R@1 = 27.1%`) | — | Strong |
| `Enveda 168` standalone `u16_zmean` / `u16_mean` (`100` cands) | **`0.17419` / `0.17905`** (`R@1 = 4.8%`, `R@25 = 71.7%`) | `>= 0.25` (`G2 = 0.54535`) | **FAIL (Kill-Gate)** |
| `TIMS Bench 17` standalone `u16_zmean` / `u16_mean` | **`0.14765` / `0.15702`** | `G2 = 0.29674` | Weak |
| Exposure: `Enveda` paired DiD vs zero-exposure `GLACIER v2` | **`-0.10091 z`** (`+0.1260` vs `+0.2269`) | `<= +0.08 z` | **PASS** |
| Exposure: formal `S0-2` on Enveda+TIMS (`177` strata, `127` clusters) | **`shift = -0.0243 z`, `DiD vs FLARE v2 = +0.0186 z`** | vs `FRNet +0.199 z` | Clean |
| Orthogonality (`Enveda 168` median Spearman vs `G2` / `FIORA v2` / `FLARE v2`) | **`0.577` / `0.519` / `0.502`** (`TIMS`: `0.427` / `0.268` / `0.378`) | — | Orthogonal |
| `P3 blind` / `P3 stereo` (CPU FP32 + GPU BF16) / `GPU-CPU parity r` | **`0.0` / `0.0` / `0.999998`** | `0.0` / `0.0` / `>= 0.999` | **PASS** |
| `model_health.py` (`phase0_best.record.json`) | **`PASS`** (`rel_l2 = 0.199..0.721`, scalars `2.047`/`2.249`) | `PASS` | **PASS** |
| Variance-locked post-AnaCross blend atop `base_0501` (`w=0.02..0.04`, `noref`) | `Enveda +0.00254 [-0.0024, +0.0103]`, `TIMS +0.00000` | `CI > 0` | Flat / Noise |
| Variance-locked post-AnaCross blend atop `stack_w22b` (`w=0.02..0.04`, `noref`) | `Enveda +0.00056 [-0.0081, +0.0097]`, `TIMS +0.00000` | `CI > 0` | Flat / Noise |
| Variance-locked forward-slot blend atop `base_0501` (`w=0.08`, `noref`) | `Enveda +0.00353 [-0.0022, +0.0122]`, **`TIMS -0.00980`** | `TIMS >= 0` | Regresses TIMS |

---

## 6. Artifacts & Scripts

- [step0_feasibility_bench.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/step0_feasibility_bench.py) -> [step0_feasibility_report.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/step0_feasibility_report.json)
- [fragment_match.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/fragment_match.py), [model_peak_frag_cross.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/model_peak_frag_cross.py)
- [build_w34a_train_pack.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/build_w34a_train_pack.py) -> [pack_manifest.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/pack_manifest.json)
- [train_peak_frag_cross.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/train_peak_frag_cross.py) -> [phase0_train_summary.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/phase0_train_summary.json), [phase0_best.record.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/phase0_best.record.json)
- [eval_peak_frag_cross.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/eval_peak_frag_cross.py) -> [eval_phase0_report.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/eval_phase0_report.json), [eval_full_local_audit.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/eval_full_local_audit.json)
- [colab_run_w34a.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/colab_run_w34a.py) -> [colab_launch_plan.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/colab_launch_plan.json)
- Unit tests: [test_w34a_peak_frag_cross.py](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/tests/test_w34a_peak_frag_cross.py)
- Summary: [summary.json](file:///home/dean/mass-spec-w34a-peak-frag-cross/pipeline/results/w34a_peak_frag_cross/summary.json)
