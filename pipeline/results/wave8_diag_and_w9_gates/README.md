# Wave 8 W8-E: Stale Record Refresh & Wave-9 `0-CU` Pre-Gate Audits (`wave8_diag_and_w9_gates`)

**Strict `0-CU` CPU audit** (`0` GPU sessions allocated, `0` CASMI files read, zero production code files touched).

---

## Executive GO / NO-GO Decision Table for Wave 9

| # | Audit / Wave-9 Item | Verdict | Key Metric / Finding | Next Action |
|---|---|---|---|---|
| **1** | **Stale Record Refresh** (`weakness_map` + `a2_local_loss` Cond A on `wave_d_s4_t1a_v2_t1c`) | **DONE** | `np_0_4 noref`: `0.7025 -> 0.7181` (`+0.0156`); library cost `-0.0508 -> -0.0377` (`-26%`); `CHO - CHNO` gap persists at **`-0.2328`** (`0.6496` vs `0.8824`); `enveda_0_4` `wrong_library_promotion` drops `23 -> 15` (`-0.0605 -> -0.0390`). | Integrator can refresh `pipeline/results/weakness_map/` on `main` from [`audit1_weakness_map_t1a_v2_t1c.json`](audit1_weakness_map_t1a_v2_t1c.json). |
| **2** | **Idea #42 Pre-Gate** — Morgan-4096 Regioisomer Collision Audit (`1.8 CU` JESTR 2D-graph tower pilot) | **CONDITIONAL_GO** | On `wave_d_s4_t1a_v2_t1c` `np_cho places_2_to_3`: `cos_FP >= 0.85` in **`30.6%`** (`nolib`, `41/134`) / **`32.2%`** (`noref`, `58/180`), exact `==1.00` only **`0.8%–1.1%`**, and `ens4` ranks winner > answer while `cos_FP >= 0.85` in **`17.9%`** (`24/134`, `nolib`) / **`14.4%`** (`26/180`, `noref`). | Moderate regioisomer bottleneck (not exact bit collision). Run `#42` (`1.8 CU`) **after** higher-priority Wave 9 items (`#39`, `#41`). |
| **3** | **Idea #47 Pre-Gate** — Unseen (`~pluskal_ms2`) `neg_only` FIORA Kill-Test (`2.0 CU` GPU retrain gate) | **NO_GO_DROP** | On `n=101` strictly unseen `neg_only` dev04 molecules (`100%` FIORA coverage): standalone `fiora_cos` MRR **`0.3735`** (med rank `4.0`) vs `s3_neg_v2` `g2_hybrid` **`0.5693`** (med rank `2.0`). 5-fold OOF `w >= 0` (0% shrink) over `wave_d_s4_t1a`: **CLL OOF `+0.0000 [0.0, 0.0]`** (`w=0.0` on all 5 folds); **MRR-grid OOF `-0.0066 [-0.0182, 0.0]`**. | **DROP `#47`** cleanly before spending `2.0 CU` GPU retraining (fails `+0.0080` MRR kill gate). |
| **4** | **Idea #39 Stage-1 Pre-Gate** — `GLACIER v2` Data Inventory, Multi-Adduct Speed & Domain-Gap Check | **GO** | **`211,591`** leak-free, non-reference CHO COCONUT 2.0 structures (`445,189` total; `4.2×` headroom for `50k` pilot). All `4/4` adducts (`[M+H]+`, `[M-H2O+H]+`, `[M-H]-`, `[M+CH2O2-H]-`) run cleanly (`253 ms/mol` 1-thread CPU -> **`0.17–0.27 CU`** L4 for `50k` pack). `Ranker v2 B EMA` `cos(real, sim)=0.637`, `cos(sim, mol)=0.575` vs `real=0.556`, linear domain AUC=`0.956`; `FLARE v2 EMA` `sim=0.898` vs `real=0.881` (`+0.017`). | **GO** for `#39` Stage-2 `50k` multi-adduct pilot pack (`0.17–0.27 CU` L4); keep `SIMULATED_INSTRUMENT_TOKEN` & controlled mixing ratio given linear AUC=`0.956`. |
| **5** | **Idea #41 Pre-Gate** — `SAFE-GPT` (`datamol-io/safe @ d162d23e`) Availability, Licence & Feasibility | **GO** | GitHub `datamol-io/safe @ d162d23e3e8c8a77b54c559e88a35d08b3b1d1b5` (`Apache-2.0`) & HF `datamol-io/safe-gpt` rev `3d5fa098...` (`apache-2.0`, standard 87M GPT-2, `pytorch_model.bin` `333.2 MB`, SHA-256 `d243f318...`) are reachable and permissive. Pure-PyTorch GPT-2 loader needs zero extra Kaggle wheels. Exact `36` MassSpecGym-unseen `not_generated` molecules (`8` Enveda, `28` Public NP) isolated. | **GO** for Wave 9 `0-CU` `<20 min` CPU scaffold-decoration kill-test (`#41`). |
| **6a** | **External Library — WUR 2025 High-Res MSn (`Zenodo 20552932`)** | **NO_GO_BLOCKED** | Zenodo record `20552933` (concept `20552932`, `CC-BY-4.0`) has `access_right: "restricted"` and `/files` returns `HTTP 403 FORBIDDEN`. No open version exists. | **DROP / SKIP** unless manual access is granted. |
| **6b** | **External Library — MetaSci timsTOF Pro 2 (`MSV000101494`, `CC0`)** | **LOW_PRIORITY_NO_GO** | `165` CSVs (`613 KB` metadata only, zero raw data) hold `648` unique named compounds (`286` CHO). Resolved `280` unique IK14s (`43.5%` sample): `234` (`83.6%`) already in `reference/`, `135` banned -> **`44` net-new IK14 (`17` CHO)** resolved (extrapolated 100% ceiling: **`~101` net-new IK14, `~39` CHO**). MGFs lack SMILES/InChIKey headers. | **SKIP / DROP** — too small (`~44–101` net-new keys) to justify 31.7 GB download & custom MetaboScape-to-MGF parser. |

---

## Audit 1 — Stale Record Refresh (`wave_d_s4_t1a` -> `wave_d_s4_t1a_v2_t1c`)

Script: [`audit1_weakness_refresh.py`](audit1_weakness_refresh.py)  
Records: [`audit1_summary.json`](audit1_summary.json), [`audit1_weakness_map_t1a_v2_t1c.json`](audit1_weakness_map_t1a_v2_t1c.json), [`audit1_weakness_map_t1a_v2_t1c.md`](audit1_weakness_map_t1a_v2_t1c.md)

| Metric (`dev04_cube`, Condition A `noref`) | `wave_d_s4_t1a` (`0.486`) | `wave_d_s4_t1a_v2_t1c` (`0.491` order base) | Delta |
|---|---:|---:|---:|
| `np_0_4` MRR@25 (`n=1,029`) | `0.7025` | **`0.7181`** | **`+0.0156`** |
| `np_0_4` library cost (`noref - nolib`) | `-0.0508 [-0.0607, -0.0415]` | **`-0.0377 [-0.0462, -0.0297]`** | **`+0.0131`** (`-25.8%` cost) |
| `np_0_4` CHO vs CHNO (`noref`) | `0.6322` vs `0.8692` (`-0.2370`) | **`0.6496` vs `0.8824` (`-0.2328`)** | Gap essentially unchanged (`-0.2328`) |
| `np_0_4` CHO share of lost score | `86.1%` | **`86.6%`** | `+0.5 pp` |
| `np_0_4` Light (`<=348 Da`) vs Heavy (`>348 Da`) | `0.6842` vs `0.7201` (`-0.0359`) | **`0.7061` vs `0.7298` (`-0.0237`)** | Gap narrowed by `34%` |
| `enveda_0_4` MRR@25 (`n=168`) | `0.8353` | **`0.8590`** | **`+0.0237`** |
| `enveda_0_4` `wrong_library_promotion` count (MRR cost) | `23` (`-0.0605`) | **`15` (`-0.0390`)** | `-8` molecules (`-35.5%` cost) |
| `timsbench` MRR@25 (`n=17`) | `0.9118` | `0.9118` | `0.0000` (`1` wrong lib promo) |
| `enveda_0_4 + timsbench` (`n=185`) `place_1` / `wrong_lib` / `p2-3 clean` | `138 / 24 / 15` | **`145 / 16 / 15`** | `+7` hit@1, `-8` wrong lib promos |

---

## Audit 2 — Idea #42 Pre-Gate: Morgan-4096 Regioisomer Collision Audit

Script: [`audit2_morgan_collision.py`](audit2_morgan_collision.py) | Record: [`audit2_morgan_collision.json`](audit2_morgan_collision.json)

| Baseline & Mode | Slice (`places_2_to_3`) | `n` | Median `cos_FP` | `cos >= 0.85` | `cos >= 0.90` | `cos >= 0.95` | `cos == 1.00` | `ens4` wrong & `cos >= 0.85` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wave_d_s4_t1a` `nolib` | `np_cho` | 140 | `0.749` | `28.6%` (40) | `12.9%` (18) | `4.3%` (6) | `0.7%` (1) | `17.1%` (24) |
| `wave_d_s4_t1a` `noref` | `np_cho` | 190 | `0.770` | `30.0%` (57) | `12.1%` (23) | `4.7%` (9) | `1.1%` (2) | `13.7%` (26) |
| **`wave_d_s4_t1a_v2_t1c` `nolib`** | **`np_cho`** | **134** | **`0.754`** | **`30.6%` (41)** | **`14.2%` (19)** | **`4.5%` (6)** | **`0.8%` (1)** | **`17.9%` (24)** |
| **`wave_d_s4_t1a_v2_t1c` `noref`** | **`np_cho`** | **180** | **`0.778`** | **`32.2%` (58)** | **`12.2%` (22)** | **`4.4%` (8)** | **`1.1%` (2)** | **`14.4%` (26)** |
| `wave_d_s4_t1a_v2_t1c` `nolib` | `enveda_0_4` | 17 | `0.771` | `41.2%` (7) | `5.9%` (1) | `0.0%` (0) | `0.0%` (0) | `17.6%` (3) |
| `wave_d_s4_t1a_v2_t1c` `noref` | `enveda_0_4` | 26 | `0.798` | `38.5%` (10) | `7.7%` (2) | `3.9%` (1) | `0.0%` (0) | `15.4%` (4) |

**Recommendation (`CONDITIONAL_GO`):** Exact Morgan-4096 collisions (`==1.00`) are rare (`~1%`), while high-overlap regioisomers (`cos_FP >= 0.85`) represent `30–41%` of `places_2_to_3` misses, with `ens4` failing on `14–18%` of them. Worth a low-cost `1.8 CU` JESTR 2D-graph tower pilot **after** `#39` and `#41`.

---

## Audit 3 — Idea #47 Pre-Gate: Strictly Unseen (`~pluskal_ms2`) `neg_only` FIORA Kill-Test

Scripts: [`audit3_fiora_prepare.py`](audit3_fiora_prepare.py), [`audit3_fiora_eval.py`](audit3_fiora_eval.py) | Record: [`audit3_fiora_killtest.json`](audit3_fiora_killtest.json)

- **Cohort:** `101` strictly unseen (`~pluskal_ms2`) `neg_only` dev04 molecules (`99` `public_natural_products` + `2` `enveda_natural_products`; `108` `pluskal_ms2`-seen molecules excluded; `100.0%` FIORA shortlist coverage across `7,773` newly simulated structures + `sim_cache`).
- **Standalone inside answer's formula (`n=93`):**
  - `fiora_cos` (`fiora_OS_v1.0.0.pt`): median rank **`4.0`**, hit@1 **`25.81%`**, MRR@25 **`0.3735`**
  - `g2_neg_cos` (`s3_neg_v2.pt`): median rank **`2.0`**, hit@1 **`38.71%`**, MRR@25 **`0.5526`** (`+0.1791` ahead)
  - `g2_hybrid` (`s3_neg_v2.pt`): median rank **`2.0`**, hit@1 **`40.86%`**, MRR@25 **`0.5693`** (`+0.1958` ahead)
- **5-fold OOF (`w >= 0`, `0%` shrinkage) on top of `wave_d_s4_t1a` (`noref=0.6767`, `nolib=0.7353`):**
  - **OOF CLL (`w >= 0`):** `w = 0.0` on all 5 folds (`0..4`) -> `noref` **`+0.0000 [0.0, 0.0]`**, `nolib` **`+0.0000 [0.0, 0.0]`**.
  - **OOF MRR-grid (`w >= 0`):** `noref` **`-0.0066 [-0.0182, 0.0]`** (`+0/-2`), `nolib` **`-0.0066 [-0.0182, 0.0]`**.
- **Recommendation (`NO_GO_DROP`):** Fails the `+0.0080` MRR kill gate decisively. **DROP `#47`** before spending `2.0 CU` GPU retraining.

---

## Audit 4 — Idea #39 Stage-1 Pre-Gate: `GLACIER v2` Data Inventory, Multi-Adduct Speed & Domain Gap

Script: [`audit4_glacier_v2_pregate.py`](audit4_glacier_v2_pregate.py) | Record: [`audit4_glacier_v2_pregate.json`](audit4_glacier_v2_pregate.json)

- **Leak-free COCONUT 2.0 Inventory (`pool.parquet`, excluding `15,330` `collect_banned_keys()`, `488` `final_slice_t1.txt`, and `274,785` `reference/` keys):**
  - Total leak-free non-reference COCONUT 2.0: **`445,189`** (`131,862` `<=348 Da`, `159,199` `348–500 Da`, `97,229` `500–850 Da`).
  - Leak-free non-reference **CHO-only**: **`211,591`** (`66,535` `<=348 Da`, `60,732` `348–500 Da`, `51,383` `500–850 Da`) — `100.0%` RDKit agreement on 300-molecule spot check, `4.2×` headroom for a `50,000`-molecule hard-CHO pilot pack.
- **Multi-adduct speed & memory (`n=32`, 1-thread CPU, peak RSS `16.7 GB`):**
  - `s3_arm3_v2.pt` `[M+H]+`: `32/32` ok (`96.2 ms/mol`), `[M-H2O+H]+`: `32/32` ok (`53.4 ms/mol`).
  - `s3_neg_v2.pt` `[M-H]-`: `32/32` ok (`52.4 ms/mol`), `[M+CH2O2-H]-`: `32/32` ok (`51.0 ms/mol`).
  - **Projected `50,000` × 4-adduct L4 GPU pilot pack:** `0.09–0.14` L4 hours = **`0.17–0.27 CU`** (`@ 1.95 CU/hr`).
- **`dev04` Real vs `GLACIER v2` Simulated Domain-Gap Check (`n=81` paired spectra: `29 [M+H]+`, `51 [M-H]-`, `1 [M+CH2O2-H]-`; `77 CHO`, `4 CHNO`):**
  - `ranker_v2_v2_B_best_ema.pt`: `cos(E_real, E_sim) = 0.6373` (`[M+H]+ 0.609`, `[M-H]- 0.652`, `[M+CH2O2-H]- 0.710`); `cos(E_sim, E_mol) = 0.5751` vs `cos(E_real, E_mol) = 0.5563` (`+0.0188`); linear domain-separability AUC = **`0.9555`** (centroid cos `0.8342`).
  - `flare_v2_ema.pt`: `flare_real = 0.8808` vs `flare_sim = 0.8975` (`gap = +0.0166`, Spearman `0.129`).
- **Recommendation (`GO`):** Ready for `#39` Stage-2 (`0.17–0.27 CU` L4 for `50k` 4-adduct pack); use `SIMULATED_INSTRUMENT_TOKEN` and controlled simulated/real mixing ratio given linear domain AUC `0.956`.

---

## Audit 5 — Idea #41 Pre-Gate: `SAFE-GPT` Availability, Licence & Feasibility

Script: [`audit5_safe_gpt_pregate.py`](audit5_safe_gpt_pregate.py) | Record: [`audit5_safe_gpt_pregate.json`](audit5_safe_gpt_pregate.json)

- **Code:** `datamol-io/safe` @ `d162d23e3e8c8a77b54c559e88a35d08b3b1d1b5` (`Apache-2.0`, reachable).
- **Weights:** HuggingFace `datamol-io/safe-gpt` rev `3d5fa0988383e898d5ac5db7cd52bf715bc37061` (`apache-2.0`, standard 12-layer / 768-dim / 12-head GPT-2, `vocab_size=1880`, `n_positions=1024`).
  - `pytorch_model.bin`: `349,389,357` bytes (`333.2 MB`), LFS SHA-256 `d243f31837ec16c8d6653b8b18aa6225469fa6cbae6057ccaf93b46af46ca8a8`.
  - `tokenizer.json`: `46,319` bytes.
- **Kaggle Offline Compatibility:** Standard GPT-2 architecture loads cleanly in ~120 lines of pure PyTorch (zero extra wheels beyond `torch` + `rdkit`).
- **Kill-test Cohort:** Exact `36` MassSpecGym-unseen `not_generated` molecules isolated (`8` `enveda_natural_products` + `28` `public_natural_products`, all `8` Enveda in `a2_18` & `check1_scaffold_overlap.json` where Top-5 seeds hold `50.0%` exact Murcko / `61.1%` generic Murcko).
- **Recommendation (`GO`):** Proceed to Wave 9 `0-CU` `<20 min` CPU scaffold-decoration kill-test (`#41`).

---

## Audit 6 — External Library Overlap Audit (WUR 2025 & MetaSci `MSV000101494`)

Script: [`audit6_external_lib_overlap.py`](audit6_external_lib_overlap.py) | Record: [`audit6_external_lib_overlap.json`](audit6_external_lib_overlap.json)

- **WUR 2025 High-Res MSn (`Zenodo 20552932` -> `20552933`, `CC-BY-4.0`):** `access_right = "restricted"`, `/files` returns `HTTP 403 FORBIDDEN`. **NO_GO_BLOCKED**.
- **MetaSci timsTOF Pro 2 (`MSV000101494`, `CC0`):** Downloaded all `165` annotation CSVs (`613 KB` total, ZERO raw data) from `massive-ftp.ucsd.edu:/v12/MSV000101494/search/Search Engine Files/`:
  - `7,606` total rows, `928` named rows, **`648`** unique named compounds (`286` CHO, `248` CHNO, `114` other).
  - Resolved `280` unique IK14s (`43.5%` of named compounds via PubChem PUG-REST): **`234`** (`83.6%`) already exist in `reference/`, `135` are in `collect_banned_keys() | final_slice_t1.txt` -> **`44` net-new IK14 (`17` net-new CHO, `11` net-new CHNO)** resolved, with an extrapolated 100%-resolution ceiling of **`~101` net-new IK14 (`~39` net-new CHO)**.
  - Peak-list `.mgf` files lack SMILES/InChIKey headers and require joining `FEATURE_ID` to MetaboScape CSVs.
  - **Recommendation (`LOW_PRIORITY_NO_GO`):** Skip — net-new yield (`~44–101` keys, `~17–39` CHO) is far too small to justify ingesting `31.7 GB`.
