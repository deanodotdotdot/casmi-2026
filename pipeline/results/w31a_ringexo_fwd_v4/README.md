# Wave 31A — `RingExo-Fwd v4` (`w31a-ringexo-fwd-v4`, Stage-1.5 Ep 24 + Full `dev04_cube` + `mass_vnp U3_B2_bio` Complete)

**Status:** ALL Wave 31A Phase-1 and Phase-2 deliverables are complete: Stage-1.5 Cosine Tail (`Ep 17..24`, 8/8 monotonic `*BEST*`, `val_non = 0.6580`, `MetaSci zs = 0.65344`, `4/4` official `pipeline/model_health.py` CLI PASS), full `dev04_cube` scoring (`334,208` rows `up_to_16` + `up_to_3`, `null_ce=merge204060`), full `mass_vnp U3_B2_bio` scoring (`31,261` virtual pairs + `116,652` exact-query-aligned `dev_2_3` DB anchors, `p3_pass = true`), and complete local `0-CU` evaluations (`eval_stage15_indb_boardsim_report.json` + `eval_mass_vnp_s15_report.json`). Both Colab VMs (`-s w31a-ringexo-s15` and `-s w31a-ringexo-vnp`) are stopped cleanly (`~11.04 CU` Stage-1.5 + `~0.54 CU` `score-vnp` = `~11.58 CU` estimated `w31a`-only Phase-2 spend; `~38.58 CU` cumulative estimated `w31a`-only spend across Stage-1 + Phase-2; raw account ledger deltas overlapped concurrent sibling `A100` sessions). Checkpoint `ringexo_v4_s15_best.pt` (`SHA-256 97de5bbe1acc...`) and all Stage-1.5 / `mass_vnp` parquets remain staged cleanly in `build/w31a_ringexo_fwd_v4/colab_out_s15/` for downstream Wave 36A complementary adduct-routed mega-forward integration. Zero edits to production files.

## 1. Scientific Goal & Architectural Orthogonality

`RingExo-Fwd v4` is a genuinely orthogonal 4th analytically exact (`0.0001 Da`) generative forward MS/MS physics simulator built to stack beside `GLACIER v2`, `FIORA v2 (w25a)`, and `FIORA-Graphormer v3 (w29a)` for both Class-3 `mass_vnp` Stage-2 scoring and in-DB reranking.

It diverges from `FIORA-Graphormer v3 (w29a)` across all three modeling axes:

1. **High-Specificity `RingExo-416` Cleavage Physics & Substructure-Gated Even-Electron 8-Carrier Engine (`pipeline/ringexo_fwd/featurizer.py`):**
   - Enumerates up to `max_frags = 416` deterministic, stereo-free fragments sorted by ascending exact neutral monoisotopic mass: 1-bond acyclic, 2-bond intra-ring Retro-Diels-Alder/heterocycle/sugar cross-ring, 2-bond internal acyclic, `O(1)` bitwise **`1-exocyclic + 2-intra-ring`** 3-bond cascades and **`2-exocyclic + 2-intra-ring`** 4-bond cascades, 3-bond internal acyclic, 3-bond fused-ring cross-cleavages, and `47` exact-mass NP parent losses (zero counterion sub-fragment bloat; substructure bitmask gating + Even-Electron H-shift parity `ee_sgl_rad1`; `-45.3%` unique masses/mol vs `w29a`, `1.868 ms/mol` single-core CPU).
2. **Pure-PyTorch Dual Atom-Bond Line-Graph GatedGCN + Ring-System Supernodes + Zero-Sync Mass-Ordered Cascade Transformer (`pipeline/ringexo_fwd/model.py`, `30,536,874` params, Zero Graphormer SPD Copy):**
   - `9` layers of edge-gated Atom-to-Atom GatedGCN (`d_atom=304`) paired with Bond-Angle Line-Graph Edge-to-Edge messaging (`d_bond=192`), explicit SSSR Ring-System Virtual Nodes (`<= 16` rings, `d_ring=176`), Global Virtual Node, and FiLM conditioning on `(adduct, instrument, ce_kind, polarity)` + continuous CE Fourier MLP.
   - `4`-layer Mass-Ordered Cascade Cross-Fragment Transformer (`d_frag=320`, `8` heads) with zero-sync vectorized Pairwise `Delta m/z` Exact Neutral-Loss Attention Bias (`_PairwiseNLBias`) and GPU-resident `DeviceEMA` (`torch._foreach_lerp_`).
3. **Dual-Space Exact-Mass Generative Objective (`pipeline/ringexo_fwd/loss.py`, `100% P(X|Y)`, Zero Exposure Leakage):**
   - `0.70` Forward Peak Loss (`scatter_add` FP32 `0.50*(1 - cos_sqrt) + 0.50*(1 - ent_sim)`) + `0.30` Exact-Mass Neutral-Loss Spectrum Loss (`nl_mz = prec_mz - peak_mz >= 10.0 Da`).
   - Inference (`pipeline/ringexo_fwd/infer.py`) outputs all 4 exact metrics: `ringexo_hybrid`, `ringexo_cosine`, `ringexo_entropy`, and `ringexo_nl_hybrid`.

## 2. Step-0 Decoy-Controlled Specificity Summary (`step0_oracle_coverage.json`)

Head-to-head on internal `val_non_e180` (`n=2,469`, `15 mDa / 20 ppm`, strict fragment-only):
- Speed: **`1.868 ms/mol`** (`2.46x` faster than `w29a`'s `4.591 ms/mol`).
- Unique masses / mol: **`782.5` ALL (`-45.3%` vs `1,429.7`)**, **`1,683.1` `>500 Da` (`-27.4%` vs `2,317.3`)**.
- Same-mass decoy `T - D`: **`0.40871` ALL (`+10.46 pp`)**, **`0.40889` `>300 Da` (`+9.51 pp`)**, **`0.42128` `>500 Da` (`+1.33 pp`)**.
- Same-formula isomer `T - D_iso`: **`0.14614` ALL (`3.58x` vs `0.04082`)**, **`0.16930` `>300 Da` (`3.03x`)**, **`0.04238` `>500 Da` (`+0.17 pp`)**.
- Stereo invariance: exact **`0.0`**.

## 3. Stage-1 Ep 1–16 Training, Model Health, Exposure, P3, and Parity

- **Training trajectory (100% leak-free `w28a` Stage-1 pack: `260,388` mols, `1,401,088` spectra, `0` `dev04` answer overlap, `0` CASMI reads):**
  - Ep 05 (L4 `bs=96`): `val_non dual = 0.61864`, `MetaSci zs = 0.61161`
  - Ep 06 (L4 `bs=144`, `739.9s`, Phase-0 gate **PASS**): `val_non dual = 0.6278`, `MetaSci zs = 0.6222`, `enveda_u16_hybrid = 0.40354` (`nl_hybrid = 0.40716`), `p0_health_rc = 0`, `p3_pass = true` (`0.0` on 259 unstripped stereoisomers on CUDA).
  - Ep 10 (L4 `bs=144`, `754.8s`): `val_non dual = 0.6424`, `MetaSci zs = 0.6430`
  - Ep 14 (L4 `bs=144`, `750.0s`): `val_non dual = 0.6516`, `MetaSci zs = 0.6497`
  - **Ep 16 (L4 `bs=144`, `752.1s`, `*BEST*` on all 16 epochs, still climbing):** `val_non fwd = 0.6541`, `nl = 0.6544`, `dual = 0.6542`, **`MetaSci zs (n=154) = 0.64898`** (`cos_sqrt_full = 0.68264`, `ent_full = 0.64858`, `hybrid_nl = 0.64915`).
- **Official `pipeline/model_health.py` on `ringexo_v4_best.record.json`:** **`PASS` (`27/27` modules)**, `min_rel_l2 = 0.196342` (`prec_head`), `max_rel_l2 = 30.072559` (`nl_pair_bias`), `0` clamped scalars, all conditioning embeddings non-zero trained norms (`adduct_emb 5.18–10.08`, `instrument_emb 5.07–7.12`, `ce_kind_emb 4.26–5.22`, `polarity_emb 4.35–5.15`).
- **`S0-2` Exposure DiD (`eval_stage1_report.json`):** **`PASS`** (`dev04_answer_train_overlap = 0`; `train_all`: `mean_dz = +0.0168`, 95% CI `[-0.0216, +0.0567] <= +0.10`; `train_non_e180`: `mean_dz = +0.0272`, 95% CI `[-0.0124, +0.0669] <= +0.10`).
- **Exact `P3` invariance (`ep16_cpu_verification.json`):** `p3_blind_max_abs = 0.0`, `p3_stereo_max_abs_diff = 0.0` (`67` unstripped stereoisomers across two separate CPU calls; plus `259` on CUDA at Ep 6).
- **200-row GPU-vs-CPU parity (`ep16_cpu_verification.json`, comparing Colab L4 BF16/TF32 `dev04_scores_full_best.parquet` directly against local CPU FP32):** `199/200` rows agree within `median = 0.00017`, `p95 = 0.00176`, `p99 = 0.00653`, `Spearman rho = 0.9988` (`hybrid`, `nl_hybrid`). One bridged 6-ring cage (`idx=13`, `FYGPGLQFFPNKRW`) differs (`0.0959`) across RDKit `2026.03.3` (local) vs `2026.09.3` (Colab); locally it is batch-invariant (`2.98e-8`) and atom-order invariant (`0.0`).
- **Saved local checkpoints & scores (`build/w31a_ringexo_fwd_v4/colab_out/full/`):**
  - `ringexo_v4_best.pt` (`234 MB`, SHA-256 `dd1c76bfa76051abfd807b83b669d6ea1bf145777c59453c4fbb33a4ec4fc74c`)
  - `ringexo_v4_resume.pt` (`585 MB`, SHA-256 `324c09284a2affd690c29bc25b777d9b05a4affd018d4ca2aecd10672bbcbe4c`, ready for Ep 17..24 / Stage-1.5)
  - `dev04_scores_full_best.parquet` (`17 MB`, `334,208` rows `up_to_16` + `up_to_3`, SHA-256 `1c6dcc3c8367f026b6c98a2e33afff9057f70418445ef29cb77b5db5fda57017`)

## 4. Stage-1 Ep-16 Standalone, Orthogonality, Class-3 Pure-Forward Ensembles, and In-DB Full-Stack Results

### 4.1 Standalone MRR@25 (`dev04_cube`, `up_to_16`, `null_ce=merge204060`)

| Model / Signal | Enveda (`168`) | TIMS Bench (`17`) | Public NP (`844`) | GNPS (`2,341`) | All (`3,370`) |
|---|---:|---:|---:|---:|---:|
| `GLACIER v2 (bf)` | `0.57116` | `0.29636` | `0.51677` | `0.48286` | `0.49481` |
| `FIORA v2 (w18b)` | `0.45572` | `0.50211` | `0.45691` | `0.44648` | `0.44983` |
| `FIORA-G3 Stage-1 (w29a)` | `0.49887` | `0.29962` | `0.47145` | `0.48977` | `0.48468` |
| `FIORA-G3 Stage-1.5 (w29a)` | `0.50935` | `0.35149` | `0.46586` | `0.48799` | `0.48282` |
| **`RingExo-416` Ep 16 `nl_hybrid`** | **`0.45926`** | **`0.32616`** (`u3: 0.37068`) | `0.45585` | `0.45361` | `0.45381` |
| **`RingExo-416` Ep 16 `hybrid`** | `0.45780` | `0.32586` (`u3: 0.37056`) | `0.45495` | `0.45405` | `0.45381` |
| **`RingExo-416` Ep 16 `entropy`** | `0.44543` | `0.29787` | **`0.46223`** | **`0.45839`** | **`0.45790`** |
| **`RingExo-416` Ep 16 `cosine`** | `0.42934` | `0.32395` | `0.43683` | `0.44349` | `0.44051` |

- Standalone Ep-16 `RingExo-416` beats `FIORA v2` on Enveda (`0.45926` vs `0.45572`), Public NP (`0.46223` vs `0.45691`), and GNPS (`0.45839` vs `0.44648`), beats `GLACIER v2` on Public NP negative mode (`n=191`: `0.44905` vs `0.43200`, `+0.01705`) and TIMS Bench (`0.32616` vs `0.29636`), and beats `FIORA-G3` Stage-1 on TIMS Bench (`0.32616` vs `0.29962`).

### 4.2 Architectural Orthogonality (Per-Molecule All-Shortlist Spearman `r`)

- vs `GLACIER v2`: mean **`0.7073`** (`median 0.7641`) all, **`0.7663`** Enveda (`0.6820` Enveda neg-only), **`0.7285`** TIMS Bench.
- vs `FIORA v2`: mean **`0.7500`** (`median 0.7921`) all, **`0.8306`** Enveda, **`0.7742`** TIMS Bench.
- vs `FIORA-G3 (w29a)`: mean **`0.7770`** (`median 0.8182`) all, **`0.8386`** Enveda, **`0.7796`** TIMS Bench.

### 4.3 Pure Forward Physics Ensembles (Zero Prior/Ranker — Class-3 `mass_vnp` Stage-2 Proxy)

| Ensemble (z-scored per molecule) | Enveda (`168`) | TIMS (`17`) | Public NP (`844`) | GNPS (`2,341`) | All (`3,370`) | Paired `ALL` 95% CI vs ref |
|---|---:|---:|---:|---:|---:|---|
| `2-way: G2 + FI2 (70/30)` | `0.60277` | `0.31305` | `0.53670` | `0.49335` | `0.50875` | Ref |
| `Pair: G2 + RX_nl (65/35)` vs `G2` | `0.59115` (`+0.01999`) | `0.30438` (`+0.00802`) | `0.53151` (`+0.01474`) | `0.49587` (`+0.01301`) | `0.50858` (`+0.01377`) | **`[+0.0074, +0.0204]`** |
| `Pair: FG3_S1.5 + RX_nl (65/35)` vs `FG3_S1.5` | **`0.52671` (`+0.01736`)** | **`0.43041` (`+0.07892`)** | **`0.48921` (`+0.02335`)** | `0.49185` (`+0.00386`) | **`0.49262` (`+0.00979`)** | **`[+0.0043, +0.0154]`** |
| `3-way: G2 + FI2 + FG3_S1.5 (50/25/25)` | `0.60559` | `0.38062` | `0.54961` | `0.50854` | `0.52302` | Ref (3-way) |
| `3-way: G2 + FI2 + RX_nl (50/25/25)` vs `2-way` | **`0.61418` (`+0.01141`)** | `0.33090` (`+0.01786`) | `0.54484` (`+0.00814`) | `0.49668` (`+0.00333`) | `0.51376` (`+0.00501`) | `[-0.0000, +0.0100]` |
| `4-way: G2+FI2+FG3_S1+RX_ent (45/20/20/15)` vs `3-way S1` | **`0.61601` (`+0.01068`)** | `0.36624` (`+0.00058`) | `0.55096` (`+0.00297`) | `0.51118` (`+0.00486`) | **`0.52564` (`+0.00466`)** | **`[+0.0006, +0.0087]`** |
| `4-way: G2+FI2+FG3_S1.5+RX_nl (45/20/20/15)` vs `3-way S1.5` | **`0.61071` (`+0.00512`)** | `0.36646` (`-0.01415`) | `0.55110` (`+0.00149`) | `0.51056` (`+0.00202`) | `0.52498` (`+0.00196`) | `[-0.0019, +0.0059]` (`+0.01622` vs 2-way) |
| `4-way: G2+FI2+FG3_S1.5+RX_nl (40/20/20/20)` vs `3-way S1.5` | `0.60552` (`-0.00007`) | **`0.40221` (`+0.02160`)** | `0.54934` (`-0.00028`) | `0.51161` (`+0.00307`) | `0.52519` (`+0.00217`) | `[-0.0023, +0.0066]` |

### 4.4 Full-Stack In-DB `0.501` & `w22b` Nested 5-Fold OOF Replay (`eval_stage1_report.json` & `eval_stage1_vs_w29a_s15_report.json`)

- **Post-`F7-AnaCross` additive `RingExo` alone (`ringexo_u16_entropy`, `postf7_wrx_0.08` chosen on 5/5 folds, `stdR == 1.0`, `0%` prior shrinkage):**
  - `stack_0501 noref`: `dev04_all = 0.66782` (**`+0.00375`**, 95% CI `[+0.0015, +0.0061]`), `GNPS = +0.00481`, `Public NP = +0.00221`, **but `Enveda 168 = 0.85629` (`-0.00198`) and `TIMS 17 = 0.90196` (`-0.00980`, 1 molecule)**.
  - `stack_w22b noref`: `dev04_all = 0.67352` (**`+0.00373`**, `[+0.0015, +0.0061]`), `Enveda = -0.00397`, `TIMS = -0.00980`.
- **Post-`F7-AnaCross` dual additive `FIORA-G3 S1 + RingExo` (`ringexo_u16_entropy`, `w3=0.10, wrx=0.10` on 4/5 folds):**
  - `stack_0501 noref`: `Enveda 168 = 0.85873` (`+0.00046`), `Public NP = +0.00032`, `GNPS = +0.00494`, `dev04_all = 0.66756` (**`+0.00348`**, `[+0.0005, +0.0065]`), `nolib Enveda = +0.00046`, `w22b Enveda = 0.86816` (`+0.00046`), `w22b ALL = +0.00335` (`[+0.0003, +0.0065]`), **but `TIMS 17 = 0.90196` (`-0.00980`, 1 molecule)**.
- **Post-`F7-AnaCross` dual additive `FIORA-G3 S1.5 + RingExo` (`ringexo_u16_nl_hybrid`, `w3=0.12, wrx=0.12` on 4/5 folds):**
  - `stack_0501 noref`: **`TIMS 17 = 0.91177` (`+0.00000`)**, `Public NP = +0.00119`, `GNPS = +0.00407`, `dev04_all = 0.66709` (`+0.00302`, `[-0.0003, +0.0065]`), `w22b ALL = +0.00304`, **but `Enveda 168 = 0.85605` (`-0.00222`)**.
- **Honest Stage-1 Verdict & Next Steps:**
  - **In-DB `0.501` reranker:** **HOLD / DO NOT SHIP Stage-1 Ep 16 yet** (per `AGENTS.md`, never ship a neural model that lowers either Enveda or TIMS Bench in-DB). Ep 16 was still climbing monotonically (`val_non` `+0.0018` from Ep 15 to Ep 16) and has not yet undergone Ep 17..24 convergence or Stage-1.5 timsTOF specialization (which gave `FIORA-G3` `+0.0105` Enveda and `+0.0519` TIMS Bench).
  - **Class-3 `mass_vnp` Stage-2:** **STRONG READY CANDIDATE** — pure forward-physics stacking already yields large, statistically significant gains over `FIORA-G3 S1.5` alone (`+0.01736` Enveda, `+0.07892` TIMS, `+0.02335` PubNP, `+0.00979` ALL `[+0.0043, +0.0154]`) and lifts the 4-way forward ensemble above 3-way `GLACIER v2 + FIORA v2 + FIORA-G3` (`+0.0051` to `+0.0107` Enveda, `+0.0020` to `+0.0047` ALL).

## 5. Phase-2 Step-1 Ep-16 Forensic Adduct & `combiner_v2` Diagnostics (`ep16_adduct_cv2_diag.json`)

### 5.1 Per-Adduct & Mass-Tier Breakdown (`RingExo-416` Ep 16 `nl_hybrid` vs `FIORA-G3 S1.5` `hybrid`, `dev04_cube u16`)

| Dataset / Slice (`n`) | `RingExo` Ep 16 `nl_hybrid` | `FIORA-G3 S1.5` `hybrid` | `RX - FG3` | Key Takeaway |
|---|---:|---:|---:|---|
| Enveda `[M+Na]+` (`34`) | **`0.49927`** | `0.43753` | **`+0.06174`** | Beats `FG3 S1.5` & `FIORA v2` (`0.45940`) |
| Enveda `[M+K]+` (`8`) | **`0.41458`** | `0.38958` | **`+0.02500`** | `has_na_k` (`n=37`): `0.46870` vs `0.41557` (`+0.05313`) |
| Enveda `[M+Cl]-` (`4`) | **`0.43939`** | `0.29861` | **`+0.14078`** | Clean chloride fragment calibration |
| Enveda `[M-H]-` (`78`) | `0.56694` | `0.57515` | `-0.00821` | Nearly tied (`+0.04644` vs `FIORA v2`) |
| Enveda `[M+H]+` (`132`) | `0.45934` | `0.51060` | `-0.05126` | Under-converged at Ep 16 (`<=300 Da` `-0.08422`) |
| Enveda `[M+FA-H]-` (`27`) | `0.31098` | `0.49850` | `-0.18752` | Primary Ep-16 gap -> targeted `1.5x` in Stage-1.5 |
| Public NP `>500 Da` (`174`) | **`0.50959`** | `0.48431` | **`+0.02528`** | Heavy-NP RingExo cleavage payoff (`+0.02722` vs `FIORA v2`) |
| Public NP `[M+Na]+` (`284`) / `[M+K]+` (`116`) | **`0.45098`** / **`0.45971`** | `0.43406` / `0.40918` | **`+0.01691`** / **`+0.05053`** | Entropy hits `0.45987` / `0.46679` |
| Public NP `[M+Cl]-` (`27`) | **`0.70370`** | `0.59198` | **`+0.11173`** | Strongest model on chloride NPs |
| TIMS Bench `non_nak` (`7`) | **`0.20990`** | `0.11077` | **`+0.09913`** | Huge lead on non-alkali TIMS Bench |
| TIMS Bench `has_na_k` (`10`) | `0.40754` | `0.52000` | `-0.11246` | Primary TIMS gap -> targeted `2.5x`/`1.5x` Na/K in Stage-1.5 |

### 5.2 Dedicated-Slot `combiner_v2` Replay (`stdR == 1.0`, `0%` prior shrinkage, `max_std_err <= 3.6e-15`)

- On `base_0501`: `ringexo_u16_nl_hybrid_all_w0.15` gives **`dev04_all +0.00429 [+0.0016, +0.0071]`** (`GNPS +0.00552`, `PubNP +0.00277`, **`enveda_has_na_k +0.00541`**), while `enveda_neg_only -0.01667` (driven by formate) and `TIMS -0.00980` pull Enveda overall to `-0.00377`. `ringexo_u16_entropy_all_w0.12` hits **`enveda_has_na_k +0.00676`**.
- On `base_0501 + FG3_S1.5_ent w=0.18 non_nak` (anchor: `ALL +0.00454 [+0.0020, +0.0072]`, `Enveda +0.00105`, `TIMS -0.00980`): adding `ringexo_u16_nl_hybrid_non_nak_w0.08` reaches **`dev04_all +0.00511 [+0.0023, +0.0081]`** (`GNPS +0.00600`, `PubNP +0.00405`, `Enveda -0.00044`, `TIMS -0.00980`); `ringexo_u16_nl_hybrid_all_w0.12` reaches **`dev04_all +0.00525 [+0.0021, +0.0086]`**.

## 6. Phase-2 Pre-GPU Verification Package (`0.0 CU` — Ready for Opus 5.5 High Audit)

- **Stage-1.5 Cosine-Tail Trainer (`pipeline/ringexo_fwd/train_s15.py`):**
  - Warm-starts from Ep-16 `ringexo_v4_resume.pt` (`ema_state_dict`, `weights_only=True`), verifies exact `ep0` `init_snap` against `ringexo_v4_best.record.json` (`max_abs_err = 2.11e-7`), runs 8 cosine epochs (`Ep 17..24`, `256k`/ep, `lr = 1.5e-4 -> 2e-6`, `e180_frac = 0.22 <= 0.25`, `DeviceEMA`).
  - Targeted bounded `[1.0, 2.5]` real-spectrum upweighting: `2.5x` `[M+Na]+/[M+K]+` non-e180 (`1.5x` e180 stepped-CE timsTOF Na/K), `1.5x` `>500 Da` non-e180, `1.5x` `[M+CH2O2-H]-` non-e180, `1.25x` QTOF, `1.5x` rare adducts `< 5,000`.
  - Differential LR groups (`high_norm_tiny_emb = 20.0x` on `n_cuts_emb`/`n_ring_cuts_emb`, `slow_emb = 10.0x` on conditioning/structural lookup tables + `nl_pair_bias.step_emb`, `cond_mlp = 3.0x` on conditioning MLPs/`prec_head`/`nl_pair_bias`, `backbone = 1.0x`) writing BOTH incremental (`ep16 -> ep24`) and full-trajectory (`ep0 -> ep24`) `model_health.py` records.
- **Combined Single-Process Scorer + `mass_vnp U3_B2_bio` (`pipeline/ringexo_fwd/infer.py` `score-s15-all` & `score-vnp`):**
  - Shared `graph_cache` + exact `sim_cache` across `up_to_16 -> up_to_3 -> S_sel P1 -> mass_vnp` (`null_ce_policy = merge204060`, `n_proc = 12`).
  - Scores all `31,261` `U3_B2_bio` virtual pairs + exact-query-aligned `dev_2_3` DB anchors (`1,157` identical queries reused directly from `dev04_scores_full_s15.parquet` + `18` differing queries live-scored on GPU) with all 4 exact metrics (`ringexo_s15_hybrid`, `ringexo_s15_nl_hybrid`, `ringexo_s15_entropy`, `ringexo_s15_cosine`).
  - Deterministic CPU FP32 `P3` (`run_deterministic_cpu_p3_check`) eliminates CUDA atomic `index_add_` nondeterminism.
- **Full-Size `30.54M` Local CPU Smoke (`cpu_smoke_s15_summary.json`, `0.0 CU`):**
  - `ep0_init_verified_max_abs_err = 2.11e-7`; `train_loss = 0.37146 -> 0.30472` across `128` real Stage-1.5 steps.
  - Official `pipeline/model_health.py` CLI: **incremental (`cpu_smoke_s15.record.json`) `PASS` (`rc=0`, `27/27`, `min_rel_l2 = 0.01287` on `n_ring_cuts_emb`)** AND **full-trajectory (`cpu_smoke_s15_ep0_to_ep24.record.json`) `PASS` (`rc=0`, `27/27`, `min_rel_l2 = 0.199132` on `prec_head`)**.
  - Exact parity & invariance: `featurizer_bit_exact_stereo = true`, `mass_vnp_reuse_vs_live_max_abs_diff = 0.0`, `sim_cache_max_abs_diff = 0.0`, `p3_deterministic_cpu`: `p3_blind_max_abs = 0.0`, `p3_stereo_max_abs_diff = 0.0`, `p3_pass = true`.
- **Fail-Closed Single-Session Colab Driver (`pipeline/ringexo_fwd/colab_run_w31a_s15.py --dry-run` -> `colab_launch_plan_s15.json`):**
  - Session `-s w31a-ringexo-s15` (`--gpus A100,L4`); verifies ALL 15 pinned SHA-256 inputs + per-member code tarball SHA-256s fail-closed before any GPU call (`casmi_files_read = 0`, `sealed_1_3_read = 0`, `final_slice_t1_overlap = 0`, `truth_columns_in_tarball = 0`). Fails closed before scoring if EITHER incremental (`ep16->ep24`) OR full-trajectory (`ep0->ep24`) `model_health.py` CLI fails on `ringexo_v4_s15_best.record.json` (and `train_s15.py` prefers `model_health_pass == True` epochs when choosing `best.pt`).
  - Honest timeout-derived CU ceilings (Option a — full `256k`/ep kept for maximum accuracy): **A100** (`bs=192`, `eval_bs=96`, `s15_train=5100s + s15_score_all=2700s + 960s` grace/transfer = `8,760s` max -> **`29.20 CU`** worst-case at `12.0 CU/hr`, `27.59 CU` at `11.34 CU/hr` ledger rate, `23.34 CU` at `9.59 CU/hr`, cap **`30.0 CU`**, expected `65–95 min` / `12.0–18.0 CU`); **L4** (`bs=144`, `eval_bs=64`, `8400s + 5400s + 960s = 14,760s` max -> **`11.19 CU`** worst-case at `2.73 CU/hr`, cap **`13.0 CU`**, expected `165–185 min` / `7.5–9.0 CU`).
- **Tests:** `43/43` passing across `pipeline/tests/test_ringexo_fwd.py` (`26/26`), `pipeline/tests/test_agent_rules.py` (`14/14`), and `pipeline/tests/test_model_health.py` (`3/3`), including signature-verified live mocked `ColabSession` non-dry-run `main()` test and B3 fail-closed test.

## 7. Stage-1.5 Ep-24 Results (`eval_stage15_indb_boardsim_report.json` & `s15_cpu_verification.json`)

### 7.1 Training, Dual `model_health.py`, `S0-2`, `P3`, and `200`-Row Parity (ALL PASS)

- **Training trajectory (L4 `bs=144`, `13.45 GB` peak VRAM, exact `ep0` `init_snap` err `0.00e+00`, `*BEST*` on all 8 epochs `Ep 17..24`):**
  - Ep 16 init: `val_non = 0.6525`, `MetaSci = 0.6489` -> **Ep 24 (`*BEST*`): `val_non fwd = 0.6579`, `nl = 0.6582`, `dual = 0.6580 (+0.0055)`, `MetaSci zs (n=154) = 0.65344 (+0.00446)`**.
- **Official `pipeline/model_health.py` CLI (`4/4` PASS, `27/27` modules, `0` clamped scalars):**
  - Incremental `ringexo_v4_s15_best.record.json` (`ep16 -> ep24`): **`PASS`**, `min_rel_l2 = 0.02207` (`cond_enc.polarity_emb`).
  - Full-trajectory `ringexo_v4_s15_best_ep0_to_ep24.record.json` (`ep0 -> ep24`): **`PASS`**, `min_rel_l2 = 0.223375` (`prec_head`).
- **`S0-2` Exposure DiD:** **`PASS`** (`dev04_answer_train_overlap = 0`; `train_all mean_dz = +0.01323`, 95% CI `[-0.02617, +0.05428] <= +0.10`; `train_non_e180 mean_dz = +0.02363`, 95% CI `[-0.01320, +0.06142] <= +0.10`).
- **Deterministic CPU FP32 `P3` (`s15_cpu_verification.json`):** `p3_blind_max_abs = 0.0`, `p3_stereo_max_abs_diff = 0.0` (`67` unstripped stereoisomers across 2 separate CPU calls, `p3_pass = true`).
- **`200`-row GPU-vs-CPU parity:** **`PASS`** (`hybrid median = 0.000215`, `p99 = 0.004632`, `Spearman rho = 0.999058`; `entropy p99 = 0.004022`, `rho = 0.999098`).
- **Saved local Stage-1.5 artifacts (`build/w31a_ringexo_fwd_v4/colab_out_s15/stage15/`):**
  - `ringexo_v4_s15_best.pt` (`234 MB`, SHA-256 `97de5bbe1acc7343d11ff70d2fc781f341530f94130e4b28fdadfff7d53c7a75`)
  - `dev04_scores_full_s15.parquet` (`17 MB`, `334,208` rows `up_to_16` + `up_to_3`, SHA-256 `857b683d5605c3e4e32a8b90f8b1e551f6ecef991b78862ab2d5075549f552e8`)

### 7.2 Stage-1.5 Standalone, Per-Adduct, Orthogonality, and Pure-Forward Ensemble Lifts

| Model / Ensemble (`dev04_cube u16`, `merge204060`) | Enveda (`168`) | TIMS Bench (`17`) | Public NP (`844`) | GNPS (`2,341`) | All (`3,370`) |
|---|---:|---:|---:|---:|---:|
| `RingExo-416` Ep 16 `nl_hybrid` / `entropy` | `0.45926` / `0.44543` | `0.32616` / `0.29787` | `0.45585` / `0.46223` | `0.45361` / `0.45839` | `0.45381` / `0.45790` |
| **`RingExo-416` S1.5 `nl_hybrid`** | `0.45484` (`-0.00442`) | **`0.41289` (`+0.08673`!)** | **`0.46117` (`+0.00531`)** | **`0.45827` (`+0.00467`)** | **`0.45860` (`+0.00479`)** |
| **`RingExo-416` S1.5 `entropy`** | **`0.46709` (`+0.02166`!)** | **`0.37395` (`+0.07608`!)** | **`0.46432` (`+0.00209`)** | **`0.46360` (`+0.00521`)** | **`0.46350` (`+0.00560`)** |
| `FIORA-G3 S1.5` `hybrid` / `entropy` | `0.50935` / `0.51148` | `0.35149` / `0.34821` | `0.46586` / `0.47345` | `0.48799` / `0.49293` | `0.48282` / `0.48825` |
| **`Pair: FG3_S1.5 + RX_S1.5_nl (65/35)` vs `FG3_S1.5`** | **`0.53186` (`+0.02251`)** | **`0.41092` (`+0.05943`)** | **`0.49159` (`+0.02573`)** | `0.49642` | **`0.49733` (`+0.01450 [+0.0089,+0.0204]`)** |
| **`4-way: G2+FI2+FG3_S1.5+RX_S1.5_ent (45/20/20/15)` vs `3-way`** | **`0.60902` (`+0.00343`)** | `0.35360` (`-0.02701`) | `0.55049` (`+0.00088`) | `0.51146` | `0.52483` (`+0.00181 [-0.0021,+0.0058]`) |

- **Orthogonality strengthened further:** mean Spearman vs `GLACIER v2 = 0.6950`, vs `FIORA v2 = 0.7429`, vs `FIORA-G3 S1.5 = 0.7677`.
- **Key adduct highlights:** TIMS Bench `non_nak` (`n=7`) jumped `0.20990 -> 0.37178` (`+0.16188` vs Ep 16, `+0.26101` over `FG3_S1.5`); TIMS Bench `has_na_k` (`n=10`) rose `0.40754 -> 0.44167` (`+0.03413`); Enveda `[M+FA-H]-` (`n=27`) entropy jumped `0.30627 -> 0.36403` (`+0.05776`); Public NP `>500 Da` (`n=174`) reached `0.51125` (`+0.02694` over `FG3_S1.5`); Public NP `[M+Cl]-` (`n=27`) hit `0.73455` (`+0.14257` over `FG3_S1.5`).

### 7.3 Honest In-DB `combiner_v2` + `boardsim_ac dev_2_3` Verdict (`HOLD / DO NOT SHIP in-DB`)

- **On `base_0501` (`dev04_cube` nested 5-fold OOF, `stdR == 1.0`, `0%` prior shrinkage):** `rx_s15_nl_hybrid_all` (`w=0.18` on 5/5 folds) achieves `dev04_all +0.00435 [+0.0013, +0.0075]`, `TIMS +0.00000`, `PubNP +0.00336`, `GNPS +0.00561`, and `boardsim_ac dev_2_3` `m7_probes = 0.50507 (+0.00218 [-0.00410, +0.00861])`, `m6 = +0.00264`, `C1 = +0.00422`, `C2A = +0.00048`, `C2B = +0.01284` — **but `Enveda 168 = -0.00794` on `dev04_cube`**.
- **Stacked on `base_0501 + FG3_S1.5 hyb w=0.18 non_nak` (anchor `m7 = 0.50504`):** `best_onFG3_rx_s15_hybrid_all` reaches `boardsim_ac dev_2_3` **`m7_probes = 0.50547 (+0.00258 [-0.00187, +0.00743])`, `m6 = +0.00280`, `C2B = +0.01892` (`+0.00745` more `Class 2B` on top of `FG3_S1.5`)** — **but on `dev04_cube` `Enveda 168 = -0.00367` vs `FG3_S1.5` (`-0.00292` vs `base_0501`) and `TIMS = -0.00980` (`1` mol)**.
- **Verdict (standalone In-DB `combiner_v2`):** **HOLD / DO NOT SHIP standalone in-DB** (violates `AGENTS.md` Enveda/TIMS non-regression gate when applied standalone or uniformly across all adducts; note Wave 36A's complementary adduct-routed mega-forward stack `non_nak = FG3_S2 ens50`, `has_na_k = RX_S1.5` leverages `ringexo_v4_s15_best.pt` cleanly for `has_na_k`!).

## 8. Class-3 `mass_vnp U3_B2_bio` Scoring & Coupled `boardsim_ac dev_2_3` Results (`eval_mass_vnp_s15_report.json`)

- **Colab `score-vnp` (`-s w31a-ringexo-vnp`, L4, `364.7s` remote / `11m47s` wall-clock = `~0.54 CU` `w31a`-only L4 spend; raw balance `296.39 -> 293.61` overlapped concurrent `A100`):**
  - Scored `31,261` `U3_B2_bio` virtual pairs (`29,773` unique SMILES, `virtual_finite_frac = 1.0`) + `116,652` exact-query-aligned `dev_2_3` DB shortlist rows (`114,852` exact-reused from `dev04_scores_full_s15.parquet` + `1,800` live-rescored across `18` differing queries), `p3_pass = true` (`0.0` blind & stereo on CPU FP32), `casmi_files_read = 0`.
  - Staged local parquets (`build/w31a_ringexo_fwd_v4/colab_out_s15/mass_vnp/`):
    - `top25_U3_B2_bio_ringexo_s15_dev23.parquet` (`1.6 MB`, SHA-256 `66407ba5d6c7361b3f68de989d584b0734277f4206cf8d2ad9c66d25132179dc`)
    - `dev23_db_shortlist_ringexo_s15.parquet` (`3.8 MB`, SHA-256 `c569552359c87564e3a7cf2e5c4dd3a65cf996244ebf6a3eca8c88c5ecacbc87`)
- **Baseline parity:** **`8/8` exact `0.00000`** `w30a U3_B2_bio` parity (`base_0501`: `k1=0.51086`, `flag=0.51570`, `frnt=0.51579`, `t275=0.51562`; `w22b`: `0.51503 / 0.51987 / 0.51997 / 0.51979`).
- **Standalone Stage-2 `C1` (`w >= 0`, `0%` prior shrinkage, nested 5-fold OOF):**
  - ListNet learns positive OOF weights for `RingExo-416 S1.5` both alone (`c_rx_ent = 0.22756`) and inside the 4-way forward ensemble (`c_g2_ent = 0.581`, `c_fg3_ent = 0.453`, `c_fi_ent = 0.119`, `c_rx_ent = 0.090`).
  - `c1_plus_rx_nl_ent` is the only arm lifting **both** `3a` and `3b` `NP-637` over `w30a`: `3a NP-637` `0.56951 -> 0.57179 (+0.00228 [-0.00218, +0.00693])` (`+0.00399` above `fg3` 3-way); `3b NP-637` `0.42595 -> 0.42937 (+0.00342 [-0.00189, +0.00886])` (`ALL 1,175`: `0.26512 -> 0.26639 [+0.00126]`; `+0.00434` above `fg3` 3-way).
- **Coupled `boardsim_ac dev_2_3` (`base_0501` PRIMARY, `n_boot = 10,000`):**
  - `KEEP1 r2r3_t30_raw` (`0.508` gate, `H1=0`, baseline `0.50962 / honest 0.50803`): `c1_only_rx_nl_ent` = `0.50941 (-0.00021 [-0.00049, +0.00059])`, `honest = 0.50790 (-0.00013)`; `c1_4way_fg3_rx_nl_ent` = `0.50930 (-0.00032)`, `honest = 0.50780 (-0.00023)`, `Env = -0.00002`, `TIMS = +0.00000`, `H1 = 0`.
  - `sufmax2_k1` (`allow_r1=False`, `H1=0`, baseline `0.51086 / honest 0.50927`): **`t0_4way_fg3_rx_nl`** (4-way `GLACIER v2 + FIORA v2 + FIORA-G3 S1.5 + RingExo-416 S1.5` matched Tier-0 gate) achieves the **#1 highest `sufmax2_k1` score overall**: **`canon_m7 = 0.51120 (+0.00034 [-0.00017, +0.00086])`**, **`probe2_honest = 0.50968 (+0.00041)`**, **`H1 = 0`**, **`Env = -0.00010`**, **`TIMS = +0.00000`**, **`NP637 = 0.54683`** (edging out both `w30a` and `ref_fg3_3way_t0 0.51115 / honest 0.50963`), while `c1_4way_fg3_rx_nl_ent` alone gives `0.51103 (+0.00017 [+0.00003, +0.00047] > 0)`, `honest = 0.50951 (+0.00024)`.
  - **Honest Class-3 verdict:** All coupled `boardsim_ac` deltas over `w30a` are `< 0.0005` (sub-noise vs `0.001`), so standalone Class-3 `C1` replacement is not warranted on its own; `ringexo_v4_s15_best.pt` remains staged cleanly in `build/` for Wave 36A's complementary adduct-routed mega-forward integration.

## 9. Phase-3 Stage-2 Real-timsTOF-NP Fine-Tuning & `50/50` EMA Bundle (COMPLETE)

### 9.1 Design, Hygiene, and Local Pre-GPU Verification (`0.0 CU`)
- **Single-hop warm-starts** directly from immutable `ringexo_v4_s15_best.pt` (`SHA-256 = 97de5bbe1acc7343d11ff70d2fc781f341530f94130e4b28fdadfff7d53c7a75`, untouched!) for BOTH Step A (`s2a_leakfree` on audited `w25a/pack`, `0` overlap with `Enveda 168`, `TIMS Bench 17`, `PubNP 844`, `GNPS 2,341`, `MetaSci 45/47`, `final_slice_t1`, `CASMI`) AND Step B (`s2b_fulldata` on audited `w25a/pack_stage2`, keeping `TIMS Bench 17/40` 100% zero-shot and `final_slice_t1.txt` 100% excluded).
- **Wave 25A `timsTOF` hygiene:** Remapped 100% of GNPS `is_timstof_np` (`14,258` in `s2a`, `14,357` in `s2b`) from `timsTOF (1)` to `QTOF (3)`, preserved native `813` Enveda + `627` MetaSci Bruker timsTOF spectra in `s2b`, and asserted `0` stray non-`e180` `timsTOF` rows remain.
- **Stage-1.5-calibrated 5-tier differential LR (`pipeline/ringexo_fwd/train_stage2.py`):** `65x` tiny count lookups (`n_cuts_emb`, `n_ring_cuts_emb`), `55x` slowest lookups (`cond_enc.polarity_emb`, `frag_type_emb`), `30x` medium lookups (`ce_kind_emb`, `instrument_emb`, `adduct_emb`, `loss_attn_emb`, `loss_id_emb`, `*.embs.`, `nl_pair_bias.step_emb`), `8x` encoders + `nl_pair_bias` + `prec_head` + `ce_cont_mlp`, `2x` projections + `peak_head`, `1x` `dual_layers` + `frag_transformer` + `loss_attn_k` (`bs=128`, `192k`/ep, `3` epochs, `lr = 1.2e-4 -> 1.5e-5`, `ema = 0.995`, `e180_frac = 0.22 <= 0.25`, sample weights bounded `[0.75, 2.5]`).
- **Hardware-checked BF16 guard (`is_bf16_amp_supported`):** Enables BF16 strictly on Ampere/Ada+ (`get_device_capability(dev)[0] >= 8` and `torch.cuda.is_bf16_supported()`); native FP32 on Turing T4 (`sm_75`) & CPU (never FP16).
- **Lossless `ringexo_v4_ensemble_v1` bundler (`pipeline/ringexo_fwd/infer.py`):** Packs `50/50` `raw_mean` EMA bundle (`ringexo_v4_s15_s2_ens50.pt`, `weights_only=True`, `default_metric="entropy"`, bit-exact reload check, refuses nested ensembles, validates `w >= 0` & finite) with strictly `1x` shared stereo-free CPU featurization across members, outputting all 4 metrics (`hybrid`, `entropy`, `cosine`, `nl_hybrid`).
- **Local `30.54M` CPU smoke (`run_cpu_smoke_s2.py`, `91.77s`, `0.0 CU`):** Both `cpu_smoke_s2a.record.json` (`min_rel_l2 = 0.025866`) and `cpu_smoke_s2b.record.json` (`min_rel_l2 = 0.024510`) passed official `pipeline/model_health.py` CLI (`rc=0`, `27/27`, `0` clamped scalars), with `1x` shared featurization (`max_abs_diff = 1.5e-8`) and `P3 = 0.0`.

### 9.2 Step A (`s2a_leakfree` — 100% Zero-Shot on Enveda 168, TIMS Bench 17, MetaSci 45)
- **Training (`train_summary_s2a_leakfree.json`, L4, 3/3 monotonic `*BEST*`):** Ep 3 `val_non = 0.61151 (+0.01152)`, `val_pub_np = 0.42420 (+0.04458)`, `metasci_zs = 0.65870 (+0.00495)`; official `pipeline/model_health.py` CLI **`PASS` (`rc=0`, `27/27`, `min_rel_l2 = 0.049108` on `frag_type_emb`, `max_rel_l2 = 0.181946` on `global_cond_proj`)**.
- **Step A -> Step B Gate (`step_a_gate_decision.json`, `eval_s2a_report.json`):** **`PASS`** (`dev04` `334,208` rows / `3,370` mols, `0` leak overlap, `casmi_files_read = 0`, `P3 = 0.0` on `67` unstripped chiral pairs in CPU FP32, `200`-row GPU-vs-CPU parity `PASS` [`fp32 max = 0.000353`, `bf16 p99 = 0.002672`, `rho = 0.999844`], spread ratios `1.0021x–1.0120x <= 1.25x`, `S0-2` exposure DiD vs `S1.5` `+0.00306 / +0.00309 / +0.02278 <= +0.10 z`).

| Step A (`dev04_cube u16`, `merge204060`, vs `RingExo S1.5`) | Enveda (`168`, 0-shot) | Env `has_na_k` (`37`) | TIMS Bench (`17`, 0-shot) | TB `has_na_k` (`10`) | Public NP (`843`) | GNPS (`2,330`) | All (`3,358`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1.5` (`entropy` / `hybrid` / `nl_hybrid`) | `0.46709` / `0.45445` / `0.45484` | `0.43716` / `0.44094` | `0.37395` / `0.41289` / `0.41289` | `0.42262` / `0.44167` | `0.46487` / `0.46179` | `0.46579` / `0.46028` | `0.46516` / `0.46013` |
| **`s2a_solo` `entropy`** | **`0.48720 (+0.02011)`** | **`0.47378 (+0.03662)`** | **`0.42101 (+0.04706)`** | **`0.49857 (+0.07595)`** | **`0.50313 (+0.03827)`** | `0.46865 (+0.00286)` | **`0.47799 (+0.01284 CI>0)`** |
| **`s2a_solo` `hybrid` / `nl_hybrid`** | `0.46247 (+0.00802)` / `0.45937 (+0.00453)` | `0.46988 (+0.02893)` | `0.41870 (+0.00581)` / `0.42044 (+0.00755)` | **`0.50179` / `0.50474 (+0.06308)`** | `0.49873 (+0.03694)` | `0.46331 (+0.00303)` | **`0.47193` / `0.47259 (+0.01235 CI>0)`** |
| `ens50_s15_s2a` `entropy` / `nl_hybrid` | `0.46837 (+0.00128)` / `0.47208 (+0.01724)` | `0.45986` / `0.47311` | `0.37906 (+0.00511)` / `0.38399 (-0.02890)` | `0.43429` / `0.43750` | `0.49856 (+0.03369)` | `0.46885 (+0.00306)` | `0.47583 (+0.01067 CI>0)` |

- Zero-shot `MetaSci 45` (`s2a_metasci45_scores.parquet`, `0` overlap): `s2a_solo` dipped modestly (`entropy 0.35259 -> 0.33384 [-0.01875]`, `nl_hybrid 0.36193 -> 0.32163 [-0.04030]`; `ens50_s15_s2a` `nl_hybrid = 0.34961 [-0.01232]`).

### 9.3 Step B (`s2b_fulldata` + `ringexo_v4_s15_s2_ens50.pt` `50/50` EMA Bundle)
- **Training (`train_summary_s2b_fulldata.json`, A100, `1,784.7s` = `29.7 min`, peak VRAM `11.72 GB`):** All `3/3` epochs passed `model_health` (`27/27`); best = Ep 1 (`val_non dual = 0.71852`, `sel = 0.27781`, `min_rel_l2 = 0.031539` on `n_ring_cuts_emb`, `max_rel_l2 = 0.139585` on `global_cond_proj`); official `pipeline/model_health.py` CLI **`PASS` (`rc=0`, `27/27`, `0` clamped scalars)**.
- **Strictly Unseen Evaluation (`eval_s2b_report.json`, `302,291` rows / `3,050` strictly unseen mols = `17` TIMS Bench + `745` unseen Public NP + `2,288` unseen GNPS, `0` overlap with `pack_stage2`, `Enveda` excluded, `casmi_files_read = 0`):**

| Step B (Strictly Unseen `dev04_cube u16`, `merge204060`, vs `S1.5`) | TIMS Bench (`17`, 0-shot) | TB `has_na_k` (`10`) | TB `non_nak` (`7`) | Unseen Public NP (`744`) | Unseen GNPS (`2,277`) | Unseen All (`3,038`) |
|---|---:|---:|---:|---:|---:|---:|
| `S1.5` `cosine` / `entropy` / `hybrid` | `0.41168` / `0.37395` / `0.41289` | `0.43111` / `0.42262` / `0.44167` | `0.38393` / `0.30442` / `0.37178` | `0.43510` / `0.45776` / `0.45390` | `0.45277` / `0.46797` / `0.46246` | `0.44821` / `0.46494` / `0.46009` |
| **`ens50_s15_s2b` `cosine`** | **`0.44449 (+0.03281)`** | **`0.48929 (+0.05817)`** | `0.38050 (-0.00343)` | **`0.46523 (+0.03013 CI>0)`** | `0.45620 (+0.00343)` | **`0.45835 (+0.01014 CI>0)`** |
| **`ens50_s15_s2b` `entropy`** | **`0.40161 (+0.02766)`** | **`0.49857 (+0.07595)`** | `0.26310 (-0.04133)` | **`0.48287 (+0.02510 CI>0)`** | `0.47042 (+0.00245)` | **`0.47308 (+0.00814 CI>0)`** |
| **`ens50_s15_s2b` `hybrid` / `nl_hybrid`** | **`0.41753 (+0.00464)`** | **`0.50179 (+0.06012)`** | `0.29717 (-0.07462)` | **`0.47818` / `0.47893 (+0.02448 CI>0)`** | `0.46654` / `0.46722 (+0.00469)` | **`0.46911` / `0.46981 (+0.00953 CI>0)`** |
| `s2b_solo` `entropy` / `hybrid` | `0.39809 (+0.02414)` / `0.40158 (-0.01131)` | **`0.49924 (+0.07662)`** / **`0.49959 (+0.05792)`** | `0.25360` / `0.26156` | **`0.48781` / `0.48970 (+0.03579 CI>0)`** | `0.46645` / `0.45928` | `0.47130 (+0.00635)` / `0.46641` |

- **Step B Safety & Integrity Audit:**
  - `model_health.py` CLI: **`PASS` (`rc=0`, `27/27`)**.
  - `P3` (`ens50`, CPU FP32, `67` unstripped chiral pairs): `p3_blind_max_abs = 0.0`, `p3_stereo_max_abs_diff = 0.0` (**`PASS`**).
  - `200`-row GPU-vs-CPU parity (`ens50`): `fp32_max = 0.000487`, `bf16_max = 0.001349`, `bf16_p99 = 0.000984`, `bf16_spearman_rho = 0.99995` (**`PASS`**).
  - Two-sided spread ratio (`s2b` vs `s15`): `1.0053x` (`TIMS Bench`), `1.0094x` (`unseen dev04`) hybrid; `1.0068x` / `1.0084x` entropy (**`PASS <= 1.25x`**).
  - `S0-2` exposure DiD (`ens50` vs `s15`): **negative on all 4 slices** (`all = -0.006364`, `non_e180 = -0.006203`, `unlocked_new = -0.001706`, `native_enveda_metasci = -0.015521`; `s2b_solo` `-0.013083` to `-0.036874`, all **`PASS <= +0.10 z`**).
  - `weights_only_roundtrip_exact = true`.
  - **Honest note on `bundle_timsbench_parity_pass = false` in `eval_s2b_report.json`:** `eval_stage2.py` compared A100 BF16 `ens50_bundle` against the mixed L4-BF16(`s15`)+A100-BF16(`s2b`) average using a hardcoded `2e-3` threshold across `1,700` TIMS Bench rows. Cross-GPU BF16 rounding produced `mean = 0.00017–0.00020`, `p99 = 0.00107–0.00132`, and `max = 0.003884` (`3–7` rows `> 0.002`) with **`0.000000` MRR@25 difference on all 4 metrics**. Direct deterministic CPU FP32 verification via standalone script `verify_s2b_ens50_cpu_fp32.py` (archived output `verify_s2b_ens50_cpu_fp32.json`, run under `MASS_SPEC_DISABLE_FAST_CHEM=1`) on the exact worst rows (`CNNOJESRGZKMKP`, `BQDIPKQTGIUKTO`, `6` rows) confirmed **`max_abs_diff = 0.0`** across all 4 metrics (`ringexo_v4_s15_s2_ens50.pt` is bit-exact lossless).

### 9.4 Staged Stage-2 Artifacts & CU Accounting (`cu_ledger_s2.jsonl`)
- **Colab CU spend (Phase 3 Stage-2):** Final successful A100 run (`-s w31a-ringexo-s2`, `7,058.4s` = `1.96h` covering `s2a_eval` + `s2b_train` + `s2b_eval`) spent **`18.11 CU`** (`252.55 -> 234.44 CU`, verified `Active assignments: 0`). Including earlier L4 `s2a_train` (`~5.28 CU` `w31a`-only; `19.65 CU` raw ledger delta during concurrent sibling A100), `ase1` L4 proxy retries (`~0.35 CU` `w31a`-only; `1.66 CU` raw), and first A100 `s2a_eval` attempt (`6.10 CU`), Phase-3 `w31a`-only spend is **`~29.84 CU`** (`45.52 CU` raw ledger delta; cumulative estimated `w31a`-only spend across Phases 1–3 = **`~68.42 CU`**).
- **Staged local artifacts (ready for Wave 36A `glacier_slot` evaluation & integration; `ringexo_v4_s15_best.pt` untouched):**
  - `build/w31a_ringexo_fwd_v4/stage2/colab_out/s2a/ringexo_v4_s2a_leakfree_best.pt` (`244,922,631 B`, SHA-256 `80432b8b8e1103f85ccd38994e8e50c436be1a40f5b0f27a105f4899ccb9b68a`)
  - `build/w31a_ringexo_fwd_v4/stage2/colab_out/s2a/s2a_dev04_scores.parquet` (`26,727,814 B`, SHA-256 `a29c53208f054c0778b12cfeb2e74fafdf7350d0d606707186c95d2d328947dc`)
  - `build/w31a_ringexo_fwd_v4/stage2/colab_out/s2b/ringexo_v4_s2b_fulldata_best.pt` (`244,922,311 B`, SHA-256 `59f035d549ad31d25b8e7b44ee7a85b75beceb3c2d310278c7a693b8a82baf85`)
  - `build/w31a_ringexo_fwd_v4/stage2/colab_out/s2b/ringexo_v4_s15_s2_ens50.pt` (`244,913,417 B`, SHA-256 `545527f807f1939ce35386886ee86bd6105bff840c481a1147b1d805f96c03e1`)
  - `build/w31a_ringexo_fwd_v4/stage2/colab_out/s2b/s2b_unseen_dev04_scores.parquet` (`24,884,085 B`, SHA-256 `eb5dcfad84712011416f7e46cb93f8b4d257c37ba7a7cfbaca25695625488c43`)
- **Final unit tests:** `49/49` PASS across `pipeline/tests/test_ringexo_fwd.py` (32), `pipeline/tests/test_agent_rules.py` (14), and `pipeline/tests/test_model_health.py` (3), plus `summary_registry.py validate` PASS.
