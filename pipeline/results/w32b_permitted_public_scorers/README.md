# Wave 32B (Phase 1): Compliance, Exposure (`S0-2`), and Complementarity Audit of the 5 Permitted Public Scorers (`0.0 CU`)

## Executive Summary

We audited all **5 explicitly permitted, documented-training-code public neural scorers** identified in `w18d_public_nb_audit/README.md` Section 5 (strictly excluding all 7 unbundled-training-code weight datasets) at **`0.0 CU` GPU cost** on local CPU (`nice -n 10`, `4` workers, zero CASMI reads, zero `sealed_1_3` reads). All 11 PyTorch checkpoints load cleanly with `weights_only=True` and run in **`0.36` to `1.84` minutes** per `40,000` shortlist pairs on Kaggle `2× T4`.

**Bottom-line verdict: `0 ADOPT`, `1 HOLD` (architecture only; do not ship pretrained weights), `4 REJECT`.** None of the 5 permitted public pretrained checkpoints adds genuine, leak-free lift on top of our `base_0501` (`0.508`) stack or on top of `base_0501 + FIORA-G3`. Every model either fails the `S0-2` rival exposure DiD gate (`+0.072 z` to `+0.551 z`, risking `MA-1A`-style hidden-test crashes) or is too weak standalone (`0.08`–`0.28` unseen MRR@25 versus `0.69`–`0.94` for `base_0501` and `0.45`–`0.59` for our own `w29a FIORA-G3`) to improve rankings without hurting unseen natural products and `TIMS Bench`.

This finding also resolves the Wave 18D RRF puzzle: the `+0.0483` Enveda `noref` ensemble jump seen in `w18d` came from Public `0.532`'s late-stage forbidden weight overlays (Stage 17 `jnliang` v7–v11 and Stage 20 `cosmorin` neon17), **not** from these 5 early-generation permitted models. We should invest our `3.5–4.0h` Kaggle GPU headroom in self-trained, `IK14`-disjoint, zero-exposure architectures (`w29a FIORA-G3`, Class-3 `RingExo-416` / `U3`, and optionally a clean in-house retrain of the `FRNet` 1/2-cut fragment-graph architecture).

---

## 1. Per-Model Verdicts & Engineering Audit Table

All 5 models train strictly on competition `train.parquet` (zero NIST or vendor libraries; `fr3to25` also uses public structure databases for negative candidates). Because `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` is a held-out 488-molecule slice of competition `train.parquet` itself, all 5 competition-trained datasets overlap `final_slice_t1.txt` (`488/488` in `fpnet`'s structure table, `424/488` in `sanpier`'s accepted table); we never evaluate or tune on `final_slice_t1.txt`.

| Model Slug | Architecture & Inputs | Training Provenance & Eval Exposure | Checkpoints, Size & Safe Load | Est. Kaggle `2× T4` (`40k` pairs) | `S0-2` DiD (`train_all` / `non-e180`) | Final Verdict |
|---|---|---|---|---:|---:|---|
| **`dmitriigluzdov/casmi26-fold-safe-fpnet`** | 8-layer Pre-LN Transformer (`d=512, 8h`, 160 peaks, sinusoidal m/z+NL+CE, 60-adduct emb) -> `10,226`-bit composite FP logits (`ECFP4/6+FCFP4+RDK6+AP+TT+MACCS`); linear `f @ z` | `train.parquet` only (`train_fivefold.py`, Apache-2.0). **100% unseen on Enveda 168** (all 5 folds exclude all 250 `enveda-np-examples`) and **100% OOF-unseen** across `TIMS Bench`, `PubNP`, `GNPS`; `45/47` zero-shot on `MetaSci` | 5× `.pt` (`49.7M` params each, `994 MB` total; `199 MB`/fold), **`weights_only=True` PASS**, 0 `.pkl` | **`0.36 min`** (1 fold) / **`0.63 min`** (5-fold `ens5`) | **`+0.551 z`** `[+0.457,+0.638]` / **`+0.562 z`** **`FAIL`** | **`REJECT`** |
| **`taeyangg4/casmi26-fr3to25-clean`** | `FRNet`: 5-layer GINE GNN (`d=128`) over Numba 1-cut/2-cut fragment-annotated molecular graph + 2-layer Peak Transformer (48 merged peaks) + 12 global stats | `train.parquet` only (`fr_train_clean_v1.py`, CC-BY-NC-SA-4.0); 96% train / 4% hash holdout (`fr_val`). **EXPOSED on `165/168` (`98.2%`) Enveda and `17/17` TIMS Bench** (train copies); `105` unseen `fr_val` + `45/47` zero-shot `MetaSci` | 1× `.pt` (`768k` params, **`3.10 MB`**), **`weights_only=True` PASS**, 0 `.pkl` | **`1.08 min`** (`1.45 ms/pair` wall on 4 CPUs, 0 errors) | **`+0.199 z`** `[+0.127,+0.266]` / **`+0.203 z`** **`FAIL`** | **`HOLD`** *(REJECT pretrained weights; HOLD arch for clean retrain)* |
| **`sanpier/casmi-spectrum-model-v1`** | `SpectrumCandidateModel`: 3-layer Transformer (`d=192, 6h`, 96 peaks, 10-octave Fourier m/z+NL, 11-adduct emb; drops 4/10 test adducts to `<unk>`) + 2-layer Morgan-2048 MLP | `train.parquet` only (`train.py`, Apache-2.0, `16` ep). `best_validation_model.pt`: 90% train / 10% holdout (`208` unseen `sp_val`). `final_model.pt`: **100% EXPOSED on Enveda & TIMS Bench**; `45/47` zero-shot `MetaSci` | 2× `.pt` (`2.96M` params, `11.87 MB` each), **`weights_only=True` PASS**, 0 `.pkl` | **`1.84 min`** (`max=1.44s/SMILES` tautomer tail) | **`-0.063 z`** `[-0.139,+0.017]` (`val`) / **`-0.051 z`** (`final`) **`PASS`** | **`REJECT`** |
| **`popwenman/casmi26-scorer-train-v80`** | Identical `SpectrumCandidateModel` (`2.96M` params), trained `52` epochs (early-stopped from 80) via `casmi26-scorer-train-v80.py` on `sanpier` kit | `train.parquet` only (`casmi26-scorer-train-v80.py`). `best_validation_model.pt`: same 90/10 holdout (`208` unseen `sp_val`). `final_model.pt`: **100% EXPOSED on Enveda & TIMS Bench**; `45/47` zero-shot `MetaSci` | 2× `.pt` (`2.96M` params, `11.87 MB` each), **`weights_only=True` PASS**, 0 `.pkl` | **`1.84 min`** (`0.13 min` if sharing FP with `v1`) | **`-0.041 z`** `[-0.113,+0.029]` (`val`) / **`-0.028 z`** (`final`) **`PASS`** | **`REJECT`** |
| **`ishankarnick/casmi-scorer-x1full`** | Identical `SpectrumCandidateModel` (`2.96M` params), trained **`210` epochs** directly on 100% of `train.parquet` | `train.parquet` only (`config_used.json`, CC-BY-NC-SA-4.0), **caveat: no `.py` driver bundled** (cites deleted `bgunshui` notebook) and **no validation ckpt**. **100% EXPOSED on Enveda, TIMS Bench, PubNP, GNPS**; only `45/47` `MetaSci` zero-shot | 1× `.pt` (`2.96M` params, `11.87 MB`), **`weights_only=True` PASS**, 0 `.pkl` | **`1.84 min`** (`0.13 min` if sharing FP) | **`+0.072 z`** `[+0.013,+0.130]` / **`+0.081 z`** **`FAIL`** | **`REJECT`** |

*Note on `fpnet` safe loading:* Upstream `ahmedberatozer/casmi26-v3-models/code/casmi/fpnet.py` line 181 calls `torch.load(..., weights_only=False)`. We verified all five `fpnet_fold0..4.pt` files load cleanly with strict `torch.load(..., weights_only=True)` and never invoke `weights_only=False`.

---

## 2. Clean Zero-Shot / Unseen Benchmark & `S0-2` Exposure Audit

We scored all 5 models (9 distinct checkpoint/ensemble tracks, including both validation-holdout and full-refit checkpoints for `sanpier_v1` and `v80`, plus `fpnet_oof`, `fpnet_fold0`, and 100%-unseen `fpnet_ens5`) across **`722` molecules (`70,380` shortlist pairs, `64,568` unique SMILES)**:
- **`MetaSci 45 strict unseen`** (`45/47` real Bruker timsTOF Pro 2 molecules strictly absent from `train.parquet` — 2 overlapping keys `PKLPQOJFHFGVBS` and `ZGIGZINMAOQWLX` are excluded from the strict slice): **100% zero-shot for all 5 models**.
- **`Enveda 168`** & **`TIMS Bench 17`**: **100% unseen / OOF-unseen for `fpnet_oof` & `fpnet_ens5`**, explicitly flagged **`EXPOSED`** for `fr3to25` and `sanpier/v80/x1full` `final_model.pt`.
- **`sp_val_unseen_208`** (`92` PubNP + `105` GNPS + `9` Enveda + `2` TIMS Bench): **100% strictly unseen** for `sanpier_v1_val`, `v80_val`, and `fpnet_oof`.
- **`fr_val_unseen_105`** (`29` PubNP + `73` GNPS + `3` Enveda): **100% strictly unseen** for `fr3to25` and `fpnet_oof`.
- **`pubchem_only_139`** (`139` non-COCONUT `pubchem_only` queries) and `488` `S_sel` queries for scaffold-clustered `S0-2` exposure DiD (vs `FLARE v2` control, non-answer rivals stratified by `molecule × Tanimoto-to-answer bin`, `2,000` bootstrap resamples).

### 2.1 Standalone MRR@25, Spearman Correlation vs `base_0501`, and `S0-2` Exposure DiD

| Track | `MetaSci 45` (`idx` / `sub25`, 100% unseen) | `Enveda 168` (`r` vs `sp_0501`) | `TIMS Bench 17` | `sp_val 208` | `fr_val 105` | `pubchem_only 139` | `S0-2` DiD `train_all` [95% CI] | `S0-2` DiD `Enveda` `non-e180` | `MetaSci 45` raw rival `z`-shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base_0501` (`nolib` / `sub25`)** | **`0.7117` / `0.7675`** | **`0.9022`** | **`0.9412`** | **`0.7222`** | **`0.6876`** | **`0.7728`** | — | — | — |
| **`w29a FIORA-G3` (self-trained)** | — | `0.4989` | `0.2996` | `0.4807` | `0.4465` | `0.5910` | `+0.056 [-0.003,+0.115]` | **`-0.068 [-0.194,+0.054]`** | — |
| `fpnet_oof` (1-fold OOF) | `0.2543` / `0.3414` | `0.2713` *(unseen, r=0.48)* | `0.2241` *(unseen)* | `0.2723` *(unseen)* | `0.2927` *(unseen)* | `0.3284` *(unseen)* | **`+0.551 [+0.457,+0.638]` FAIL** | **`+0.532 [+0.391,+0.655]`** | **`+0.600 z`** |
| `fpnet_ens5` (5-fold, unseen only) | **`0.2886`** / **`0.3589`** | **`0.3041`** *(unseen, r=0.50)* | *n/a (exposed)* | *n/a* | *n/a* | *n/a* | **`+0.567 [+0.440,+0.684]` FAIL** | **`+0.575 [+0.431,+0.703]`** | **`+0.634 z`** |
| `fr3to25` (`fr_model.pt`) | **`0.2799`** / `0.3295` | `0.2687` *(EXP, r=0.59)* | `0.1390` *(EXP)* | `0.3596` *(MIX)* | **`0.3102`** *(unseen)* | `0.5231` *(MIX)* | **`+0.199 [+0.127,+0.266]` FAIL** | **`+0.167 [+0.019,+0.317]`** | **`+0.161 z`** |
| `sanpier_v1_val` (16 ep, 90%) | `0.1640` / `0.2154` | `0.0775` *(MIX, r=0.28)* | `0.0438` *(MIX)* | `0.1363` *(unseen)* | `0.1591` *(MIX)* | `0.1485` *(MIX)* | `-0.063 [-0.139,+0.017]` **PASS** | `-0.078 [-0.257,+0.089]` | `-0.036 z` |
| `sanpier_v1_final` (16 ep, 100%) | `0.1190` / `0.1663` | `0.0838` *(EXP, r=0.29)* | `0.0748` *(EXP)* | `0.1297` *(EXP)* | `0.1688` *(EXP)* | `0.1606` *(EXP)* | `-0.051 [-0.130,+0.029]` **PASS** | `-0.068 [-0.252,+0.105]` | `+0.006 z` |
| `v80_val` (52 ep, 90%) | `0.1675` / `0.2232` | `0.1249` *(MIX, r=0.40)* | `0.0711` *(MIX)* | `0.1754` *(unseen)* | `0.2378` *(MIX)* | `0.2856` *(MIX)* | `-0.041 [-0.113,+0.029]` **PASS** | `-0.030 [-0.207,+0.130]` | `-0.180 z` |
| `v80_final` (52 ep, 100%) | `0.1739` / `0.2257` | `0.1152` *(EXP, r=0.37)* | `0.0917` *(EXP)* | `0.2098` *(EXP)* | `0.2456` *(EXP)* | `0.3171` *(EXP)* | `-0.028 [-0.096,+0.043]` **PASS** | `-0.018 [-0.207,+0.153]` | `-0.097 z` |
| `x1full_final` (210 ep, 100%) | `0.2231` / `0.2675` | `0.2500` *(EXP, r=0.45)* | `0.2310` *(EXP)* | `0.3684` *(EXP)* | `0.3986` *(EXP)* | `0.5923` *(EXP)* | **`+0.072 [+0.013,+0.130]` FAIL** | `+0.074 [-0.105,+0.231]` | `-0.062 z` |

### 2.2 Direct Memorization Inflation Proof (`final_model.pt` minus `best_validation_model.pt` on `sp_val 208`)

Comparing the exact same `SpectrumCandidateModel` architecture across training duration reveals clean monotonic memorization inflation:
- **`sanpier_v1` (16 ep):** `0.1363 -> 0.1297` (`-0.0066 [-0.0344, +0.0200]`, zero overfitting, `S0-2 DiD = -0.051 z`).
- **`popwenman v80` (52 ep):** `0.1754 -> 0.2098` (`+0.0344 [+0.0028, +0.0662]`, `80W/45L`, mild memorization, `S0-2 DiD = -0.028 z`).
- **`ishankarnick x1full` (210 ep vs `v80_val`):** `0.1754 -> 0.3684` (**`+0.1930 [+0.1460, +0.2413]`**, `118W/27L`, massive memorization inflation, pushing `S0-2 DiD` to **`+0.072 z / +0.081 z` `FAIL`**!).
- **Why `fpnet_oof` still fails `S0-2` at `+0.551 z` despite being fold-safe:** Even when the query molecule is 100% unseen (`Enveda 168`, `MetaSci 45`, or fold `k`), `FPNet`'s 49.7M-parameter 10,226-bit fingerprint model boosts any **rival candidate** present in its 4 training folds by **`+0.55 z`** over unseen candidates. On unseen hidden-test molecules (Class 2A/2B/3), that seen-rival bias actively pushes the unseen true answer *downward*.

---

## 3. Additive Lift onto `base_0501` (`stdR == 1.0`, `0%` Prior Shrinkage, `w >= 0`) & `FIORA-G3` Synergy

All variance-locked blends enforce exact `stdR == 1.0` (`max_stdR_abs_err < 1e-13`) and `0%` prior shrinkage post-`F7-AnaCross`.

| Model Track | Nested 5-Fold OOF on Clean Unseen Scope [95% CI] | `w=0.10` `Enveda 168` | `w=0.10` `TIMS Bench 17` | `w=0.10` Clean Unseen (`sp_val` or `fr_val`) | `w=0.10` `pubchem_only 139` | `MetaSci 45` `VL w=0.15` / `RRF sub25 w=0.15` | On top of `base_0501 + FIORA-G3` (`w=0.10`, `Ev` / `clean`) |
|---|---|---|---|---|---|---|---|
| **`base_0501 + w29a FIORA-G3 (w=0.15)`** | *Self-trained benchmark* | **`+0.0042`** *(4W/4L)* | **`+0.0000`** *(0W/0L)* | **`+0.0067` (`spV`) / `+0.0099` (`frV`)** | **`+0.0054`** *(11W/5L)* | — | *Baseline (`dev04_all +0.0039`, `38W/24L`)* |
| `fpnet_oof` | **`+0.00000`** (`w=0.0` on 5/5 folds, `dev04_675`) | **`-0.0201`** *(4W/9L)* | `-0.0098` *(0W/1L)* | `-0.0115` (`spV`) / `-0.0110` (`frV`) | `-0.0096` *(6W/7L)* | `+0.0016` / `-0.0005` | **`-0.0232`** / **`-0.0186`** (`spV`) |
| `fpnet_ens5` (unseen only) | **`-0.00595`** `[-0.0149, 0.0]` (`Enveda 168`) | **`-0.0160`** *(4W/8L)* | *n/a* | *n/a* | *n/a* | `+0.0026` / `-0.0004` | **`-0.0133`** / *n/a* |
| `fr3to25` (`fr_model.pt`) | **`-0.00078`** `[-0.0131, +0.0077]` (`fr_val 105`) | `+0.0087` *(EXP!)* | `-0.0098` *(0W/1L)* | `+0.0048` (`frV`, 6W/1L) | `+0.0004` *(6W/2L)* | **`+0.0040`** / **`+0.0014`** *(2W/0L)* | `+0.0033` *(EXP)* / **`-0.0008`** (`frV`) |
| `sanpier_v1_val` | `+0.00062` `[+0.00002, +0.00138]` (`w=0.03`, `spV`) | `-0.0032` *(3W/6L)* | `-0.0392` *(0W/2L)* | `-0.0063` (`spV`, 5W/10L) | `-0.0077` *(5W/9L)* | `+0.0072` / `-0.0012` | **`-0.0186`** / **`-0.0071`** (`spV`) |
| `v80_val` | **`-0.00001`** (`sp_val 208`) | `-0.0062` *(MIX)* | `-0.0098` *(0W/1L)* | **`-0.0135`** (`spV`) | `-0.0018` *(MIX)* | `+0.0124` / `-0.0010` | **`-0.0060`** / **`-0.0144`** (`spV`) |
| `v80_final` | `-0.00220` *(EXP diag)* | `-0.0040` *(EXP)* | `-0.0098` *(0W/1L)* | `-0.0116` *(EXP)* | `-0.0023` *(EXP)* | `+0.0111` / `-0.0038` | **`-0.0091`** / **`-0.0102`** (`spV`) |
| `x1full_final` | `+0.00697` *(EXP diag, CI crosses 0)* | **`-0.0012`** *(EXP)* | `+0.0000` *(EXP)* | `+0.0021` *(EXP)* | `+0.0112` *(EXP)* | **`-0.0019`** / **`-0.0001`** | **`-0.0063`** / `+0.0022` *(EXP)* |

### 3.1 Exact Tail-Locked Mode (`fr3to25` Ranks 3–25, `-rank + w * z`) & RRF Check

Testing `taeyangg4`'s exact Ranks-3–25 locked mode (`keep=2`) and RRF (`k=4, 10`) confirms that locking Ranks 1–2 eliminates the `TIMS Bench` `-0.0098` Rank-2→3 flip (`ev-70f7877841ae4d90`, razor-thin margin `31.587` vs `31.586`) and gives `+0.00344` (`3W/0L`) on `MetaSci 45` at `w=3.0`, **but still regresses on clean unseen `fr_val 105`** (`-0.00308 [-0.0097, +0.0036]`, `4W/7L` at `w=3.0`; `-0.00073` at `w=2.0`) and regresses on `Enveda 168` (`-0.00099`, `0W/2L`). At tiny `w=0.5`, the effect is noise (`+0.00058` `2W/0L` on `fr_val`, `+0.00000` on `Enveda`, `TIMS Bench`, and `MetaSci 45`). Similarly, RRF (`k=4` and `k=10`) produces `<= +0.0008` noise at `w=0.10` and sharp regressions (`-0.01` to `-0.38`) at `w >= 0.20` for every model.

---

## 4. Actionable Strategic Recommendation for Option A (`0.570+`)

1. **Do NOT attach any of the 5 permitted public model checkpoints to our `0.508` production stack.** All 5 either fail `S0-2` exposure DiD (`fpnet` `+0.551 z`, `fr3to25` `+0.199 z`, `x1full` `+0.072 z`) or fail to lift `base_0501` and `base_0501 + FIORA-G3` on unseen benchmarks (`sanpier_v1`, `v80`).
2. **Double down on self-trained, `IK14`-disjoint, high-signal models** inside our `3.5–4.0h` Kaggle GPU headroom:
   - **`w29a FIORA-G3`** already delivers clean `+0.004` to `+0.010` additive lift on the exact same cohort where all 5 permitted public models failed.
   - If we later want a fast (`~1 min` on `2× T4`), orthogonal 1-cut/2-cut combinatorial fragment-graph paradigm, **retrain `FRNet` (`fr3to25` architecture) from scratch on our own `IK14`-disjoint anti-exposure training pack** (using balanced PubChem/COCONUT hard negatives and/or fragment-annotation-only node/edge channels to eliminate its `+0.199 z` chemical-prior DiD) rather than shipping `taeyangg4`'s exposed weights.

---

## 5. Artifacts & Reproducibility

- [`step1_build_audit_and_cohort.py`](step1_build_audit_and_cohort.py) — strict `weights_only=True` audit, `final_slice_t1.txt` overlap check, `base_0501` reconstruction, and deterministic `722`-molecule benchmark cohort builder.
- [`step2_score_permitted_models.py`](step2_score_permitted_models.py) — local CPU (`nice -n 10`, `4` workers, `0.0 CU`) scorer for all 5 models (9 tracks) with per-family disk caching and latency telemetry.
- [`step3_analyze_complementarity.py`](step3_analyze_complementarity.py) — standalone MRR@25, Spearman correlations, `S0-2` scaffold-cluster exposure DiD, variance-locked (`stdR == 1.0`) additive lift, RRF, tail-locked Ranks-3–25, MetaSci official `OI.score`, and `FIORA-G3` synergy evaluator.
- [`step1_compliance_audit.json`](step1_compliance_audit.json) & [`phase1_permitted_scorers_report.json`](phase1_permitted_scorers_report.json) — complete machine-readable records backing every number above.
- All downloaded datasets, checkpoints, cohort parquets, and score caches remain strictly under gitignored `build/w32b_permitted_public_scorers/`.
