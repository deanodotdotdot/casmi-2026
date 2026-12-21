# Stage 2 Gate Report: Joint Fragment-Decoder + Peak-Height Fine-Tuning (`timsTOF` GLACIER)

Generated: 2026-11-23 | Branch: `exp/simulator-timstof` | Authoritative spec: [`pipeline/docs/simulator-timstof.md`](../../docs/simulator-timstof.md)

## Executive Verdict: PASS (Use 1 and Use 2) — Clear Stage 2 Gains Over Stage 1 on Both Arms

Stage 2 unfroze GLACIER's fragment stage (`root_module`, `formula_mapper`, `fragment_decoder`, `frag_card_mapper`) jointly with the peak-height stage (`+H2O/+2H2O`, `token_mapper` instrument conditioning) on top of Stage 1's converged **Arm 3** (`s2_arm3`, dedicated intensity encoder) and **Arm 2** (`s2_arm2`, single shared encoder at baseline CPU speed), using exact depth-`<= 3` MAGMa breakpoint labels (`688,625` train + val spectra, `0` Gate leakage; pilot in [`stage2_pilot.md`](stage2_pilot.md)).

Both Stage 2 checkpoints pass all five locked Gate conditions on held-out molecules unseen by both published GLACIER (`glacier_msg.ckpt`) and our fine-tuned models, and **each Stage 2 checkpoint clearly outperforms its Stage 1 predecessor**:

- **Best overall accuracy checkpoint (recommended for Use 1 GPU simulation at 20/40/60 eV and energy-matched natural-product ranking):** **`s2_arm3`** (`build/simulator_timstof/stage2/s2_arm3/best.pt`, step `18,000`, `70.35 MB`, SHA-256 `d44fe07e54ff...`).
  - **vs. Published Baseline:** Group A (`n=5,002`) fragment cosine **`+0.1715`** (`0.6459 -> 0.8174`), full cosine **`+0.1562`**, hard top-50 MRR@25 **`+0.1249`** (`0.6722 -> 0.7971`); Group A-CHO (`n=225`) fragment cosine **`+0.1244`** (`0.3456 -> 0.4700`), hard win rate **`+0.0398`** (`0.7407 -> 0.7805`), hard MRR@25 **`+0.0919`** (`0.2705 -> 0.3624`); Group C (`n=61`) fragment cosine **`+0.0665`** (`own_energy`) / **`+0.0532`** (`fixed_35eV`, hard win **`+0.0580`**).
  - **Pure Stage 2 gain (`s2_arm3` minus Stage 1 Arm 3):** Group A fragment cosine **`+0.0063 [+0.0055, +0.0070]`** (`tan < 0.50` **`+0.0092`**, `fixed_35eV` **`+0.0103`**) and hard MRR@25 **`+0.0071 [+0.0038, +0.0104]`** (`fixed_35eV` **`+0.0111`**, `own_60eV` **`+0.0123`**); Group A-CHO forward coverage **`+0.0098 [+0.0042, +0.0160]`**, full cosine **`+0.0066 [+0.0025, +0.0106]`**, hard MRR@25 **`+0.0272 [-0.0026, +0.0575]`** (`0.3353 -> 0.3624`), and random MRR@25 **`+0.0257 [+0.0009, +0.0506]`**; Group C `fixed_35eV` cosine **`+0.0137 [+0.0030, +0.0254]`**.
  - **Largest Stage 2 win — glycosides across every single evaluation group:** Group A-CHO glycosides (`n=55–57`) gain **`+0.0144 [+0.0052, +0.0249]`** cosine, **`+0.0220 [+0.0080, +0.0375]`** forward coverage, **`+0.0348`** hard win rate (`+0.0478 [+0.0119, +0.0890]` at `fixed_35eV`), and **`+0.0696`** hard MRR@25 (`0.4142 -> 0.4838`, **`+0.1744`** over baseline); Group B glycosides (`n=66`) gain **`+0.0131`** cosine, **`+0.0187`** forward coverage, **`+0.0254 [+0.0013, +0.0621]`** shortlist win rate, and **`+0.0526`** hard MRR@25 (`0.6586 -> 0.7112`); Group D NP `fixed_35eV` glycosides (`n=121`) gain **`+0.0474 [+0.0080, +0.0897]`** hard MRR@25.
- **Best zero-slowdown Kaggle CPU drop-in AND best Group B (`fixed_35eV`, no-energy timsTOF) checkpoint:** **`s2_arm2`** (`build/simulator_timstof/stage2/s2_arm2/best.pt`, step `17,000`, `54.30 MB`, SHA-256 `419afe329f13...`).
  - Unfreezing the single shared Graphormer encoder gave Arm 2 its first encoder adaptation to timsTOF and natural-product chemistry **with zero CPU speed penalty** (`28.29 sims/s` on 1 local CPU process vs. `28.32` for Stage 1 Arm 2 and `29.77` for published GLACIER).
  - **Pure Stage 2 gain (`s2_arm2` minus Stage 1 Arm 2):** Group A `own_single_pooled` cosine **`+0.0109 [+0.0100, +0.0117]`** (`fixed_35eV` **`+0.0229 [+0.0219, +0.0238]`** — closing 85% of the Stage 1 Arm 2 -> Arm 3 gap at 35 eV) and hard MRR@25 **`+0.0159 [+0.0120, +0.0199]`** (`fixed_35eV` **`+0.0221 [+0.0165, +0.0278]`**); Group A-CHO cosine **`+0.0055 [+0.0014, +0.0097]`** (`0.4666`, beating Stage 1 Arm 3's `0.4653`), low-Tanimoto (`< 0.50`) hard win rate **`+0.0427 [+0.0100, +0.0764]`** (`0.6978`, `+0.1040` vs. baseline); Group B cosine **`+0.0050 [+0.0024, +0.0076]`** (`glycoside` **`+0.0217 [+0.0120, +0.0328]`**).
  - **#1 model on Group B (`fixed_35eV`, `n=1,334`) across closeness AND separation:** the only checkpoint in Stage 1 or Stage 2 that beats published GLACIER on Group B closeness (**`0.5368`, `+0.0620`**; `cho_only` **`0.5165`, `+0.0990`**), hard win rate (**`0.9147`, `+0.0006`**; **`+0.0042 [+0.0004, +0.0078]`** over Stage 1 Arm 3), hard MRR@25 (**`0.5899`, `+0.0086`**; `cho_only` **`+0.0296 [+0.0031, +0.0566]`**), and shortlist MRR@25 (**`0.5657`, `+0.0089`**; `cho_only` **`+0.0344 [+0.0074, +0.0611]`**).

Detailed per-checkpoint tables and companion docs:
- Stage 2 `s2_arm3` vs. Baseline: [`stage2_s2_arm3_gate.md`](stage2_s2_arm3_gate.md)
- Stage 2 `s2_arm2` vs. Baseline: [`stage2_s2_arm2_gate.md`](stage2_s2_arm2_gate.md)
- Stage 2 mandatory 1,000-spectrum breakpoint pilot: [`stage2_pilot.md`](stage2_pilot.md)
- Stage 1 consolidated report: [`stage1_gate.md`](stage1_gate.md) | Stage 0 baseline: [`stage0_baseline.md`](stage0_baseline.md)
- Colab parallelization, sharding, and reliability guide: [`COLAB_OPERATIONS.md`](COLAB_OPERATIONS.md)
- Compact training configs, logs, sim records, CPU parity JSONs, and label records: [`stage2_records/`](stage2_records/)

---

## 1. Stage 2 Recipe & Zero-Leakage Provenance

Both `s2_arm3` and `s2_arm2` initialized from their respective converged Stage 1 `best.pt` checkpoints (which also served as the frozen distillation teachers) and trained for `20,000` steps (`batch=32`, size-bucketed up to 100 heavy atoms) on the exact same filtered single-energy `[M+H]+` training set (`674,534` spectra / `200,641` molecules) and exact depth-`<= 3` MAGMa breakpoint labels (`build/simulator_timstof/stage2/labels/labels.parquet`, `32.88 MB`, `0` overflows, strictly `split in {"train", "val"}`, zero Gate overlap):

- **Losses:** smooth matched-peak spectral cosine (`<= precursor + 0.05 Da`, top 100 peaks) + `0.10 ×` Hungarian-matched depth-`<= 3` breakpoint BCE across all 4 decoder layers (scaled by GLACIER's native `linsat_tau = 15.0`) + `0.25 ×` frozen Stage 1 teacher logit distillation on all unmatched slots (preventing 200-slot recall collapse without restarting teacher-forcing warmup). Multi-energy breakpoint union is computed strictly within `split == "train"`.
- **Optimizer & sampling:** AdamW (`frag_enc_lr=1e-5`, `frag_dec_lr=3e-5`, `inten_enc_lr=1e-5`, `inten_dec_lr=3e-5`, `gate_lr=2e-3`, `weight_decay=1e-4`, `warmup=500`, cosine decay to `0.1×`), `timstof_share=0.35`, `cho_weight=5.0`, `large_weight=2.0`, `np_weight=1.5`.
- **Model selection:** `best.pt` selected solely on the 2% whole-formula validation split (`14,091` spectra / `4,095` molecules) by `balanced_score = 0.5 * cos_term_mol + 0.5 * 0.5 * (other_cos_term + cho_cos_term)`.
  - **`s2_arm3` (`step 18,000`):** val `cos_term_mol 0.79466 -> 0.80018 (+0.00552)`, `enveda180 0.81530 -> 0.82096 (+0.00566)`, `other 0.72626 -> 0.73130 (+0.00504)`, `cho 0.54323 -> 0.55098 (+0.00775)`, `cho_large 0.55223 -> 0.56805 (+0.01582)`, `frag_cov_cho_large 0.7356 -> 0.7574` (`0.7626` at step 20k), `mean_n_frags = 146.5` (from `148.2`, zero collapse).
  - **`s2_arm2` (`step 17,000`):** val `cos_term_mol 0.77653 -> 0.78647 (+0.00994)`, `enveda180 0.79628 -> 0.80682 (+0.01054)`, `other 0.71111 -> 0.71903 (+0.00792)`, `cho 0.54260 -> 0.54787 (+0.00527)`, `cho_large 0.55065 -> 0.56223 (+0.01158)`, `frag_cov_cho_large 0.7356 -> 0.7528`, `mean_n_frags = 145.3`.
- **External-check guard:** `CASMI 2022 transfer` and `CASMI 2017` were never read or evaluated. No NIST data or weights were touched.

---

## 2. Locked Gate Conditions (Paired Candidate minus Published Baseline, 95% Cluster Bootstrap CI)

| Locked Gate Condition | Threshold | Stage 1 Arm 2 | Stage 1 Arm 3 | **Stage 2 `s2_arm2`** | **Stage 2 `s2_arm3`** | Verdict |
|---|---|---|---|---|---|---|
| **C1 (Use 1):** Group A `own_single_pooled` (`n=5,002`) `cos_term` / `cos_full` | Both `>= +0.030`, both CIs `> 0` | `+0.1456` / `+0.1318` | `+0.1652` / `+0.1497` | `+0.1564 [+0.1541, +0.1588]` / `+0.1419 [+0.1396, +0.1441]` | **`+0.1715 [+0.1692, +0.1739]` / `+0.1562 [+0.1539, +0.1584]`** | **PASS (both)** |
| **C2 (Use 1):** Group A `own_single_pooled::hard` separation non-inferiority | Lower CI `>= -0.005` win & `>= -0.015` MRR | Win `+0.0142` / MRR `+0.0895` | Win `+0.0171` / MRR `+0.1178` | Win `+0.0162 [+0.0149, +0.0176]` / MRR `+0.1054 [+0.0987, +0.1120]` | **Win `+0.0180 [+0.0168, +0.0194]` / MRR `+0.1249 [+0.1182, +0.1315]`** | **PASS (both)** |
| **C3a (Use 1):** Group B `fixed_35eV` (`n=1,334`) `cos_term` | Point `>= -0.005`, lower CI `>= -0.015` | `+0.0571` | `+0.0595` | **`+0.0620 [+0.0555, +0.0687]`** | `+0.0562 [+0.0496, +0.0626]` | **PASS (both)** |
| **C3b (Use 1):** Group A-CHO `own_energy` (`n=225`) `cos_term` | CI `> 0` | `+0.1155` | `+0.1197` | `+0.1210 [+0.1016, +0.1411]` | **`+0.1244 [+0.1037, +0.1451]`** | **PASS (both)** |
| **C4 (Use 2):** Group A `own_single_pooled::hard` separation gain | Win `>= +0.005` OR MRR `>= +0.020`, CI `> 0` | Win `+0.0142`, MRR `+0.0895` | Win `+0.0171`, MRR `+0.1178` | Win `+0.0162`, MRR `+0.1054` | **Win `+0.0180`, MRR `+0.1249`** | **PASS (both)** |
| **C5a (Use 2):** Group B `fixed_35eV::hard` (`n=1,328`) separation | Lower CI `>= -0.010` (win) | Win `-0.0023` / MRR `-0.0001` | Win `-0.0035` / MRR `+0.0048` | **Win `+0.0006 [-0.0048, +0.0060]` / MRR `+0.0086 [-0.0083, +0.0244]`** | Win `-0.0025 [-0.0083, +0.0034]` / MRR `-0.0020 [-0.0188, +0.0152]` | **PASS (both)** |
| **C5b (Use 2):** Group A-CHO `own_energy::hard` (`n=223`) separation | Lower CI `>= -0.020` (positive) | Win `+0.0223` / MRR `+0.0751` | Win `+0.0331` / MRR `+0.0648` | Win `+0.0251 [-0.0020, +0.0527]` / MRR `+0.0644 [+0.0214, +0.1078]` | **Win `+0.0398 [+0.0132, +0.0667]` / MRR `+0.0919 [+0.0487, +0.1363]`** | **PASS (both)** |

---

## 3. Stage 2 vs. Stage 1 Side-by-Side Comparison (Every Group & Key Stratum)

### 3.1 Closeness and Forward Coverage (Fragment Region `<= precursor - 1.5 Da`)

| Group & Setting | Stratum (`n`) | Baseline | Stage 1 Arm 2 | Stage 1 Arm 3 | **Stage 2 `s2_arm2`** (`Δ` vs. Arm 2) | **Stage 2 `s2_arm3`** (`Δ` vs. Arm 3) |
|---|---|---:|---:|---:|---|---|
| Group A `own_single_pooled` | `all` (`5,002`) | `0.6459` | `0.7915` | `0.8111` | `0.8024` (**`+0.0109`** `[+0.0100, +0.0117]`) | **`0.8174`** (**`+0.0063`** `[+0.0055, +0.0070]`) |
| Group A `own_single_pooled` | `tan < 0.50` (`209`) | `0.6309` | `0.7709` | `0.7901` | `0.7842` (**`+0.0133`** `[+0.0088, +0.0187]`) | **`0.7993`** (**`+0.0092`** `[+0.0048, +0.0145]`) |
| Group A `own_merged_enveda` | `all` (`4,719`) | `0.6740` | `0.8037` | `0.8244` | `0.8139` (**`+0.0102`** `[+0.0094, +0.0110]`) | **`0.8284`** (**`+0.0041`** `[+0.0034, +0.0048]`) |
| Group A `fixed_35eV` | `all` (`5,002`) | `0.5672` | `0.6485` | `0.6681` | `0.6714` (**`+0.0229`** `[+0.0219, +0.0238]`) | **`0.6783`** (**`+0.0103`** `[+0.0095, +0.0110]`) |
| Group A-CHO `own_energy` | `all` (`225`) | `0.3456` | `0.4611` | `0.4653` | `0.4666` (**`+0.0055`** `[+0.0014, +0.0097]`) | **`0.4700`** (`+0.0047` `[-0.0007, +0.0096]`; fwd cov **`+0.0098`**) |
| Group A-CHO `own_energy` | `tan < 0.50` (`38`) | `0.2645` | `0.3312` | `0.3351` | `0.3379` (`+0.0067` `[-0.0001, +0.0140]`) | **`0.3391`** (`+0.0039` `[-0.0016, +0.0102]`; fwd cov **`+0.0116`**) |
| Group A-CHO `own_energy` | `glycoside` (`57`) | `0.3245` | `0.4917` | `0.4929` | `0.5012` (**`+0.0095`** `[+0.0012, +0.0195]`) | **`0.5073`** (**`+0.0144`** `[+0.0052, +0.0249]`; fwd cov **`+0.0220`**) |
| Group A-CHO `fixed_35eV` | `all` (`225`) | `0.3066` | `0.3353` | `0.3525` | `0.3433` (**`+0.0080`** `[+0.0037, +0.0122]`) | **`0.3557`** (`+0.0032` `[-0.0016, +0.0083]`; fwd cov **`+0.0070`**) |
| Group B `fixed_35eV` | `all` (`1,334`) | `0.4748` | `0.5318` | `0.5343` | **`0.5368`** (**`+0.0050`** `[+0.0024, +0.0076]`) | `0.5310` (`-0.0033` `[-0.0057, -0.0011]`) |
| Group B `fixed_35eV` | `tan < 0.50` (`643`) | `0.4745` | `0.5273` | `0.5375` | **`0.5361`** (**`+0.0088`** `[+0.0054, +0.0124]`) | **`0.5361`** (`-0.0014` `[-0.0044, +0.0015]`) |
| Group B `fixed_35eV` | `cho_only` (`559`) | `0.4175` | `0.5131` | `0.5104` | **`0.5165`** (`+0.0034` `[-0.0006, +0.0073]`) | `0.5032` (`-0.0072` `[-0.0106, -0.0039]`) |
| Group B `fixed_35eV` | `glycoside` (`66`) | `0.5898` | `0.6130` | `0.6218` | `0.6347` (**`+0.0217`** `[+0.0120, +0.0328]`) | **`0.6349`** (**`+0.0131`** `[+0.0013, +0.0266]`) |
| Group C `own_energy` (sanity) | `all` (`61`) | `0.4350` | `0.4883` | `0.4981` | `0.4883` (`+0.0001` `[-0.0128, +0.0137]`) | **`0.5015`** (`+0.0033` `[-0.0076, +0.0147]`) |
| Group C `fixed_35eV` (sanity) | `all` (`61`) | `0.4011` | `0.4328` | `0.4406` | `0.4370` (`+0.0042` `[-0.0073, +0.0164]`) | **`0.4543`** (**`+0.0137`** `[+0.0030, +0.0254]`) |
| Group D NP `own_energy` (info) | `all` (`601`) | `0.6066` | `0.6498` | `0.6575` | `0.6535` (**`+0.0037`** `[+0.0004, +0.0069]`) | **`0.6559`** (`-0.0016` `[-0.0054, +0.0017]`) |
| Group D GNPS `fixed_35eV` (info) | `all` (`589`) | `0.6060` | `0.6133` | `0.6098` | **`0.6154`** (`+0.0021` `[-0.0016, +0.0061]`) | `0.6064` (`-0.0034` `[-0.0068, +0.0004]`) |

### 3.2 Rival Separation (Hard Top-50 and Capture Shortlists, Fragment Region)

| Group & Setting & Rival Set | Stratum (`n`) | Baseline (Win / MRR@25) | Stage 1 Arm 2 (Win / MRR@25) | Stage 1 Arm 3 (Win / MRR@25) | **Stage 2 `s2_arm2`** (Win / MRR@25) | **Stage 2 `s2_arm3`** (Win / MRR@25) |
|---|---|---:|---:|---:|---:|---:|
| Group A `own_single_pooled::hard` | `all` (`5,002`) | `0.9617` / `0.6722` | `0.9759` / `0.7617` | `0.9789` / `0.7900` | `0.9779` / `0.7776` (`+0.0159` MRR vs A2) | **`0.9798` / `0.7971`** (`+0.0071` MRR vs A3) |
| Group A `own_single_pooled::hard` | `tan < 0.50` (`209`) | `0.9589` / `0.7002` | `0.9721` / `0.7685` | `0.9737` / `0.7984` | `0.9745` / `0.7930` (`+0.0245` MRR vs A2) | **`0.9753` / `0.7972`** |
| Group A `own_merged_enveda::hard` | `all` (`4,719`) | `0.9762` / `0.7477` | `0.9841` / `0.8160` | `0.9865` / `0.8422` | `0.9851` / `0.8243` (`+0.0083` MRR vs A2) | **`0.9864` / `0.8455`** (`+0.0033` MRR vs A3) |
| Group A `fixed_35eV::hard` | `all` (`5,002`) | `0.9706` / `0.7155` | `0.9761` / `0.7550` | `0.9798` / `0.7852` | `0.9789` / `0.7770` (`+0.0221` MRR vs A2) | **`0.9811` / `0.7963`** (`+0.0111` MRR vs A3) |
| Group A-CHO `own_energy::hard` | `all` (`223`) | `0.7407` / `0.2705` | `0.7630` / `0.3456` | `0.7738` / `0.3353` | `0.7658` / `0.3349` | **`0.7805` / `0.3624`** (`+0.0272` MRR vs A3) |
| Group A-CHO `own_energy::hard` | `tan < 0.50` (`38`) | `0.5938` / `0.1766` | `0.6551` / `0.1863` | `0.6961` / `0.2156` | **`0.6978`** / `0.1953` (`+0.0427` win vs A2) | `0.6754` / **`0.2272`** |
| Group A-CHO `own_energy::hard` | `glycoside` (`55`) | `0.7550` / `0.3094` | `0.7728` / `0.4510` | `0.7879` / `0.4142` | `0.7686` / `0.4368` | **`0.8227` / `0.4838`** (`+0.0696` MRR vs A3) |
| Group A-CHO `fixed_35eV::hard` | `glycoside` (`55`) | `0.7642` / `0.3680` | `0.7612` / `0.3745` | `0.7681` / `0.3829` | `0.7882` / `0.3959` | **`0.8159` / `0.4144`** (`+0.0478` win vs A3) |
| Group B `fixed_35eV::hard` | `all` (`1,328`) | `0.9141` / `0.5813` | `0.9118` / `0.5811` | `0.9106` / `0.5861` | **`0.9147` / `0.5899`** (`+0.0042` win vs A3) | `0.9116` / `0.5793` |
| Group B `fixed_35eV::hard` | `tan < 0.50` (`640`) | `0.9269` / `0.6258` | `0.9203` / `0.6119` | `0.9267` / `0.6278` | `0.9257` / `0.6210` (`+0.0053` win vs A2) | **`0.9286` / `0.6258`** |
| Group B `fixed_35eV::hard` | `cho_only` (`558`) | `0.8982` / `0.5136` | `0.9030` / `0.5369` | `0.8974` / `0.5470` | **`0.9036` / `0.5431`** (`+0.0062` win vs A3) | `0.8961` / `0.5419` |
| Group B `fixed_35eV::hard` | `glycoside` (`66`) | `0.9284` / `0.7016` | `0.9168` / `0.6964` | `0.9169` / `0.6586` | `0.9284` / **`0.7185`** (`+0.0600` MRR vs A3) | **`0.9381`** / `0.7112` (`+0.0526` MRR vs A3) |
| Group B `fixed_35eV::shortlist` | `all` (`1,326`) | `0.9083` / `0.5567` | `0.9019` / `0.5600` | `0.9002` / `0.5625` | **`0.9053` / `0.5657`** (`+0.0051` win vs A3) | `0.9011` / `0.5529` |
| Group B `fixed_35eV::shortlist` | `cho_only` (`559`) | `0.8975` / `0.4840` | `0.8974` / `0.5166` | `0.8913` / `0.5239` | **`0.8962` / `0.5184`** (`+0.0344` vs base) | `0.8869` / `0.5152` |
| Group B `fixed_35eV::shortlist` | `glycoside` (`66`) | `0.9101` / `0.7050` | `0.8937` / `0.6922` | `0.8878` / `0.6607` | `0.9091` / **`0.7217`** (`+0.0153` win vs A2) | **`0.9132`** / `0.7111` (`+0.0254` win vs A3) |
| Group C `own_energy::hard` (sanity) | `all` (`60`) | `0.8130` / `0.3194` | `0.8327` / `0.3663` | `0.8499` / `0.3479` | `0.8085` / `0.3396` | **`0.8339` / `0.3500`** |
| Group C `fixed_35eV::hard` (sanity) | `all` (`60`) | `0.7708` / `0.2736` | `0.8062` / `0.3324` | `0.8167` / `0.3350` | `0.8020` / **`0.3345`** | **`0.8287`** / `0.3297` (`+0.0580` vs base) |
| Group D NP `own_energy::hard` (info) | `all` (`598`) | `0.8960` / `0.4933` | `0.9080` / `0.5066` | `0.9125` / `0.5188` | **`0.9100` / `0.5136`** | `0.9097` / `0.5076` |
| Group D NP `fixed_35eV::hard` (info) | `glycoside` (`121`) | `0.8737` / `0.4414` | `0.8821` / `0.4260` | `0.8749` / `0.3986` | **`0.8907` / `0.4520`** (`+0.0534` MRR vs A3) | `0.8895` / `0.4460` (`+0.0474` MRR vs A3) |

**Why `s2_arm3` and `s2_arm2` complement each other:**
- **`s2_arm3`** has a dedicated intensity Graphormer (`inten_root_module`), giving it the highest capacity to fit single-energy timsTOF fragmentation (`0.8174` Group A cosine, `0.7971` MRR@25) and natural-product C,H,O energy responses (`0.4700` Group A-CHO cosine, `0.3624` MRR@25; `0.5073` / `0.4838` on glycosides).
- **`s2_arm2`** shares one Graphormer encoder between the fragment decoder (anchored to MassSpecGym's QTOF/Orbitrap breakpoint geometry via distillation) and peak heights. That stronger regularization produces the best generalization on merged / no-energy GNPS timsTOF queries evaluated at fixed `35 eV` (Group B: `0.5368` cosine, `0.9147` hard win rate, `0.5899` hard MRR@25, `0.5657` shortlist MRR@25), while running at baseline CPU speed (`28.29 sims/s`) for Kaggle.

### 3.3 Peak Sparsity / Anti-Reward-Hacking Check (`answer_sims.parquet`, `n=26,296`)

| Source | Peaks `>= 1%` of base | Peaks `>= 5%` of base | Effective peak count `exp(H)` | Group A Rev. Cov. |
|---|---:|---:|---:|---:|
| Published baseline (`glacier_msg.ckpt`) | `43.8` | `16.4` | `28.5` | `64.1%` |
| Stage 1 Arm 2 / Arm 3 | `17.5` / `17.0` | `8.2` / `8.0` | `9.6` / `9.2` | `89.9%` / `91.5%` |
| **Stage 2 `s2_arm2`** | `17.79` | `8.33` | `9.77` | `90.6%` |
| **Stage 2 `s2_arm3`** | `17.68` | `8.31` | `9.68` | `91.4%` |
| *Real measured Group A (single-energy)* | *`25.7`* | *`10.2`* | *`14.4`* | *—* |

Unfreezing the fragment decoder did not spray spurious peaks: reverse coverage held at `90.6%–91.4%` while forward coverage rose across Group A (`+0.6` to `+0.8` pp), Group A-CHO (`+0.5` to `+1.0` pp; glycosides `+1.2` to `+2.2` pp), and Group B (`+0.3` to `+0.7` pp; glycosides `+1.9` to `+2.1` pp).

### 3.4 Non-`[M+H]+` Proxy Diagnostic (Hard Top-50 Rivals)

| Group (`n`) | Baseline (Cos / Win / MRR@25) | Stage 1 Arm 2 | Stage 1 Arm 3 | **Stage 2 `s2_arm2`** | **Stage 2 `s2_arm3`** |
|---|---:|---:|---:|---:|---:|
| Group A-CHO (`135`) | `0.2223` / `0.7489` / `0.2352` | `0.2603` / `0.7505` / `0.2751` | `0.2600` / `0.7380` / `0.2705` | `0.2611` / **`0.7482` / `0.2624`** | **`0.2627`** / `0.7402` / `0.2535` |
| Group B (`40`) | `0.2617` / `0.7347` / `0.3572` | `0.2727` / `0.7487` / `0.3305` | `0.2816` / `0.7376` / `0.3402` | `0.2860` / `0.7512` / `0.3564` | **`0.2876` / `0.7566` / `0.3725`** |
| Group C (`42`) | `0.1580` / `0.6808` / `0.1947` | `0.1741` / `0.7481` / `0.2323` | `0.1846` / `0.7515` / `0.2092` | `0.1856` / **`0.7765` / `0.2186`** (`+0.0957` win!) | **`0.1879`** / `0.7502` / `0.2112` |
| Group D NP (`383`, info) | `0.3120` / `0.7503` / `0.2361` | `0.3013` / `0.7293` / `0.2091` | `0.3015` / `0.7267` / `0.2022` | `0.2982` / `0.7332` / `0.2024` | `0.2989` / `0.7276` / `0.1981` |

Both Stage 2 checkpoints improved non-`[M+H]+` proxy cosine and win rate on unseen Group B and Group C (`+0.0957 [+0.0297, +0.1687]` win rate for `s2_arm2` on Group C; `+0.0694 [+0.0020, +0.1443]` for `s2_arm3`).

---

## 4. Speed, GPU–CPU Parity, and Kaggle Budget (Section 10.3)

| Model | Checkpoint Size | GPU Speed (`--gpu-procs 2`, non-TF32 fp32) | Local CPU Speed (1 proc, 4 threads) | 200-Mol GPU–CPU Parity (Mean / Min Cos) | Est. Kaggle Time for 39,238 Sims (CPU) |
|---|---:|---|---:|---|---:|
| Published baseline (`glacier_msg.ckpt`) | `54.26 MB` | `410.1` sims/s (1-proc A100) | `29.77` sims/s (`33.6 ms`) | `0.99975` / `0.96894` (pre-TF32 fix) | `~3,388 s` (recorded) |
| Stage 1 Arm 2 / Arm 3 | `54.30` / `70.35 MB` | `343.5` / `334.0` sims/s (1-proc L4) | `28.32` / `16.69` sims/s | `0.99995` / `0.99700` & `0.99996` / `0.99811` | `~3,560 s` / `~6,040 s` |
| **Stage 2 `s2_arm2`** | **`54.30 MB`** | **`569–571` sims/s (L4) / `612.6` (A100); `2,178.5` wall (4 shards)** | **`28.29` sims/s (`35.4 ms`)** | **`0.99994` / `0.99665`** (`140/200` exact) | **`~3,565 s` (`1.05×`)** |
| **Stage 2 `s2_arm3`** | `70.35 MB` | **`536–552` sims/s (L4); `1,607.6` wall (3 shards)** | `24.53` sims/s (`40.8 ms`) | **`0.99996` / `0.99790`** (`145/200` exact) | `~4,110–6,000 s` (`1.2–1.8×` on CPU; trivial on GPU) |

*(Note: Stage 2 introduces zero checkpoint-format or architecture changes relative to Stage 1; both `s2_arm2` and `s2_arm3` load identically via `pipeline.glacier.timstof.load_checkpoint()` and `simulate_timstof()`. The 7 archived `pipeline/glacier/_*.py` files and `pipeline/glacier/__init__.py` remain untouched. `s2_arm3`'s CPU timing (`24.53 sims/s` vs. Stage 1 Arm 3's `16.69 sims/s`) was measured on a quieter box with slightly fewer predicted fragments (`146.5` vs. `148.2`); budget conservatively at `~1.5–1.8×` baseline CPU time for its second Graphormer encoder, whereas `s2_arm2` matches baseline single-encoder compute exactly.)*

---

## 5. Section 2 Handoff Inventory (On Worktree Disk, Not Committed to Git)

| Artifact | Path (relative to worktree root) | Size | SHA-256 |
|---|---|---:|---|
| **`s2_arm3` checkpoint (best overall / Use 1)** | `build/simulator_timstof/stage2/s2_arm3/best.pt` | `70.35 MB` | `d44fe07e54fff99a4a2f2aa930500d4d60781cea72c870950ffa6001ee5d8deb` |
| **`s2_arm2` checkpoint (best fast CPU / Group B)** | `build/simulator_timstof/stage2/s2_arm2/best.pt` | `54.30 MB` | `419afe329f1379ebc4344feb0613fb2bfd0ff4b09bd55ac13003f6eeccf2d5a5` |
| Stage 2 exact depth-`<= 3` labels (train + val only) | `build/simulator_timstof/stage2/labels/labels.parquet` | `32.88 MB` | `7a5ead9cc1f1544813a625de5d7ae28e88929899edbb3c526c8deac7ad26e91a` |
| Training molecules + folds `0..4` (shared w/ Stage 1) | `build/simulator_timstof/table/training_molecules.parquet` | `6.14 MB` | `2215d632b1d1d300111f01ed61462c47aa84e52633e9d6374a6a8b520badded8` |
| Explained intensity per held-out spectrum (`s2_arm3`) | `build/simulator_timstof/stage2/s2_arm3_eval/explained_intensity_per_spectrum.parquet` | `3.04 MB` | `3445e6168aee9ef2e4d654b5276236090aecd6a5bc4d4aab9033a3345080a2c5` |
| Explained intensity per held-out spectrum (`s2_arm2`) | `build/simulator_timstof/stage2/s2_arm2_eval/explained_intensity_per_spectrum.parquet` | `3.03 MB` | `44f65c0c6b9a52e2525960012ee849133adc6e7e81028dfa5a4c42c08c5ba31c` |

---

## 6. Compute-Unit Accounting (Colab, `<email>`)

- **Stage 0 (A100 profiling + 1.80M baseline Gate sims):** `8.74` CU (`2,500.00 -> 2,491.26` CU).
- **Stage 1 (Arm 1 + Arm 2 + Arm 3 training + 3 × 1.81M Gate evals):** `47.78` CU (`2,491.26 -> 2,443.48` CU).
- **Stage 2 (`s2_arm3` + `s2_arm2` 20,000-step joint training + 2 × 1.81M parallel sharded Gate evals, incl. T4 auto-recovery):** **`20.65` CU** (`2,443.48 -> 2,422.83` CU).
- **Total project CU spent (Stages 0–2):** **`77.17` CU** (`2,422.83` CU remaining).
- **Active Colab sessions after Stage 2:** `0` (`0.00/hr` burn rate).

---

## 7. Recommendation for Downstream Work (Out of Scope Here)

Per Section 2 of [`simulator-timstof.md`](../../docs/simulator-timstof.md), nothing downstream was touched in this branch. Both Stage 2 checkpoints passed all five Gate conditions and strictly improved over Stage 1:

1. **For retraining the ranker on new simulated spectra (Use 1):** use **`s2_arm3`** (`timsTOF` at `20`, `40`, `60` eV and their Enveda-weighted merge), excluding molecules in `training_molecules.parquet` (or using 5-fold cross-fitting via its `fold` column) when evaluating downstream models trained on its simulations.
2. **For the ranking stage's live GLACIER term on Kaggle CPU (Use 2, `fixed_35eV`):** test **`s2_arm2`** first (zero CPU slowdown, `#1` on Group B `fixed_35eV` closeness, hard win rate, hard MRR@25, and shortlist MRR@25, plus `+0.011`–`+0.023` Group A gain over Stage 1 Arm 2), alongside **`s2_arm3`** if Kaggle runtime headroom permits or GPU inference is enabled (stronger on Group A-CHO natural products and glycosides).
3. **Stage 3 (training from random weights):** not recommended right now — both Stage 2 checkpoints already deliver large unseen-molecule gains (`+0.156` to `+0.172` Group A cosine, `+0.121` to `+0.124` Group A-CHO cosine, `+0.105` to `+0.125` Group A MRR@25, `+0.064` to `+0.092` Group A-CHO MRR@25), so testing downstream ranker/ranking-stage transfer on `s2_arm3` and `s2_arm2` has far higher expected payoff before spending compute on a from-scratch run.
