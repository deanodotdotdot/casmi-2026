# Stage 0 Audit S0-4: Peak Co-Occurrence & Replicate Detection/Censoring Audit

**Task:** Stage 0 Signal & Feasibility Audit `S0-4` (gates Track D `F6-PeakSeq-Censor`)  
**Compute:** `0.0 CU` (CPU-only)  
**Branch:** `rex-swarm/2-544246/s0-peak`  
**Script:** [`audit_s0_peak.py`](audit_s0_peak.py)  
**Full Machine Report:** [`s0_peak_report.json`](s0_peak_report.json)  
**Authoritative Recommendation for Track D (`F6-PeakSeq-Censor`):** **`NO_GO`** (Tasks 1–3 establish strong physical censoring & cascade CMI, but the apples-to-apples `queries/up_to_3_spectra.parquet` Task 4 probe through the pinned `9c500075` scorecard fails Axis C, `P1`, and the 20-knockoff gate).

---

## 1. Data Hygiene, Ban Verification & Opened-Path Manifest

- **Banned-key exclusion:** `15,330` total banned keys loaded via `collect_banned_keys()` + `identity.load_protected()` (`579` `final_slice_t1` protected keys; `0` CASMI files read).
- **Unbanned `combined.parquet`:** `2,235,970` -> `1,842,212` unbanned rows (**`0` banned overlap** in `inchikey14` and `molecule_key`).
- **Task 4 Apples-to-Apples `OpenedPathManifest` (pinned `9c500075` scorecard):** `18` allowlisted files opened (`queries/up_to_3_spectra.parquet` ONLY — `0` `up_to_16_spectra.parquet` reads), **`0` locked paths**, **`0` CASMI paths**, **`0` `sealed_1_3` paths**, **`0` `S_conf` rows**, **`0` inspected Enveda molecules**.
- **Pinned Scorecard Snapshot:** `orthogonal_scorecard.py` commit `9c500075` (`sha256: 133aec3839b1969e...`) + `basis_registry.json` (`sha256: 3368af6ee7f3649f...`).

---

## 2. Task 1: Compatible Real Replicate Cohort (Split-Before-Sampling)

Exact replicate groups share `(inchikey14, adduct, instrument_type, ingest_lib, ce_kind, ce_key)` with distinct `(observation_key, source_id)` and `num_peaks >= 3`. Molecules were partitioned 80/20 by Murcko `scaffold_group_id` **before** pairing replicates (**`0` scaffold overlap**, **`0` `inchikey14` overlap**).

| Cohort Metric | Value |
|---|---:|
| Total compatible replicate groups / pairs | `89,874` / `731,697` |
| Non-`enveda-180` replicate groups / pairs | `85,734` / `727,315` |
| `enveda-180` replicate groups / pairs | `4,140` / `4,382` (`0.60%` of pairs) |
| Unique molecules / Train scaffolds / Val scaffolds | `31,490` / `17,017` / `4,176` |
| Sampled train / val pairs (`e180 <= 25%` enforced) | `12,000` (`25.00%` e180) / `4,000` (`20.35%` e180) |

Top replicate `instrument_class` groups: `Orbitrap` (`61,104`), `QTOF` (`21,013`), `timsTOF` (`4,140`), `unknown` (`2,173`), `ion trap` (`1,002`), `QQQ` (`442`). Top `ingest_lib`s: `pluskal_ms2` (`37,391`), `riken` (`15,004`), `gnps` (`14,846`), `spectraverse` (`5,536`), `enveda-180` (`4,140`), `massbank` (`4,093`), `multims2` (`4,087`).

---

## 3. Task 2: Empirical & Parametric Peak-Detection / Censoring Curves (`Astra I3`)

Evaluated on `435,978` MS2 fragment-peak detection events (`333,904` train, `102,074` val; `10 mDa` match tolerance; `mz < precursor_mz - 1.5 Da`).

### Validation Calibration (Scaffold-Disjoint Val Replicates, `N = 102,074` peaks)

| Censoring Model | Brier | Log-Loss | ECE (15-bin) | ROC-AUC |
|---|---:|---:|---:|---:|
| **Full Censoring Logistic** (`log I`, `m/z`, `num_peaks`, `peak_count_raw`, `peak_discarded_share`, `inst`, `ce_kind`) | **`0.1526`** | **`0.4661`** | **`0.0122`** | **`0.8343`** |
| **Deployable Acq Logistic** (omits `peak_count_raw`/`peak_discarded_share`, usable on `dev04` queries) | `0.1567` | `0.4765` | `0.0135` | `0.8250` |
| **Intensity-Only Logistic** (`log I`, `(log I)^2`) | `0.1999` | `0.5854` | `0.0225` | `0.6921` |
| Constant base-rate baseline (`P = 0.671`) | `0.2228` | `0.6377` | `0.0059` | `0.5000` |

Acquisition metadata adds **`+0.1422` ROC-AUC** and **`-0.1193` Log-Loss** over intensity alone. Empirical `P(detect)` varies strongly with `peak_discarded_share` (`<0.05`: `0.669` vs `>=0.50`: `0.293`), `num_peaks` (`<10`: `0.418` vs `>=100`: `0.822`), `m/z` (`<100`: `0.714` vs `>=500`: `0.305`), and `ce_kind` (`missing`: `0.479`, `single`: `0.706`, `stepped`: `0.760`).

### Instrument-Specific Intensity Thresholds (Median Acquisition Metadata)

| Instrument Class | Val Peaks | Overall `P(detect)` | Intensity for `P >= 0.90` | Intensity for `P <= 0.50` | `P(I=0.05)` | `P(I=0.50)` |
|---|---:|---:|---:|---:|---:|---:|
| **Orbitrap** | `52,079` | `0.7231` | **`0.0403`** | **`0.00138`** | `0.9107` | `0.9703` |
| **timsTOF** | `32,342` | `0.6798` | **`0.0392`** | **`0.00135`** | `0.9120` | `0.9707` |
| **QTOF** | `14,076` | `0.4885` | **`0.6222`** | **`0.01040`** | `0.7186` | `0.8910` |
| **QQQ** | `358` | `0.5447` | *not reached* | **`0.01876`** | `0.6389` | `0.8500` |
| **ion trap** | `1,325` | `0.0876` | *not reached* | `1.00000` | `0.1444` | `0.3509` |

---

## 4. Task 3: Top-48 MS2 Peak Co-Occurrence & Conditional Mutual Information

Computed strictly on **`29,687` non-`enveda-180` real spectra** (`0%` `enveda-180`, 1 spectrum per `inchikey14`, 80/20 scaffold split).

1. **Pairwise Mutual Information (`0.02 Da` top-128 neutral-loss tokens, conditioned on `precursor_mass_bin` & `polarity`):**
   - Mean real MI = **`0.000808` bits** vs within-stratum permuted null **`0.000126` bits** (`6.4x` null; excess `0.000682` bits, 95th pct `0.00351`, max `0.03271` bits).
   - Top co-occurring pairs are canonical chemical cascades: `(15.02, 16.04 Da)` CH3/CH4 (`0.0327` bits), `(18.02, 46.00 Da)` H2O/HCOOH (`0.0273` bits), `(46.00, 64.02 Da)` HCOOH/HCOOH+H2O (`0.0271` bits), `(18.02, 36.02 Da)` 1x/2x H2O (`0.0269` bits).
2. **Out-of-Sample Conditional Entropy Reduction (Descending-m/z Top-48 Cascades):**
   - Full vocabulary (`200 + <OTHER>`, `136,079` val tokens): `H(p_t | mass, pol) = 1.6219` -> `H(p_t | p_{t-1}, ...) = 1.4276` (`ΔH1 = +0.1942` bits) -> `H(p_t | top-3, ...) = 1.3357` (`ΔH3 = +0.2862` bits).
   - **Isolating True Chemical Dependency from Descending-Mass Sorting (`16,538` in-vocab val tokens):**
     - Real spectra: `ΔH1 = 2.0869` bits, `ΔH3 = 2.1771` bits (`+0.0902` bits from top-3 over `p_{t-1}`).
     - Sorted-order independent-peak null: `ΔH1 = 1.1959` bits, `ΔH3 = 1.1787` bits (`-0.0172` bits from top-3).
     - **True chemical cascade dependency beyond sorting:** **`ΔH1 = +0.8910` bits**, **`ΔH3 = +0.9984` bits**.
3. **Matched Measured Non-e180 Same-Formula Close-Isomer Discrimination (`Tanimoto >= 0.50`):**
   - `2,980` same-molecule replicate pairs vs `1,813` same-formula close-isomer pairs (`3,006` unique scaffolds, 5-fold scaffold-grouped CV):
     - Marginal peak vectors alone: ROC-AUC **`0.7572`**, Log-Loss `0.5520`.
     - Marginal + 2nd-order peak co-occurrence (`|mz_i - mz_j|` pairwise diffs): ROC-AUC **`0.7721`** (**`ΔAUC = +0.0149` [95% scaf CI `+0.0088, +0.0206`]**, **Log-Loss gain `+0.0116` [`+0.0063, +0.0168`]**).

---

## 5. Task 4 (Authoritative Apples-to-Apples Addendum): `up_to_3_spectra` Scorecard Evaluation (`dev04` `S_sel`, `K_sameF >= 2`)

> **Important Confound Resolution:** An initial Task 4 run accidentally read `queries/up_to_16_spectra.parquet`, producing an apparent `+0.00620` `ΔNLL_⊥(B_full)` lift (`enveda = +0.01178`) that was confounded by seeing up to 16 spectra vs `dev04_cube`'s `up_to_3_spectra.parquet`. The authoritative evaluation below reads **strictly `queries/up_to_3_spectra.parquet`** (apples-to-apples with `dev04_cube`) and runs BOTH `censor_neg_ev_up3` and `raw_1bond_cov_up3` through `@s0-scorecard`'s pinned **`9c500075`** fail-closed harness (`P1` `S*` donor-centering across `497,693` compatible `(row, donor)` pairs, `P2` Twin-Swap, `P3` blind & all-row stereo-stripped invariance, `n_knockoffs = 20`, `n_boot = 2000`, Holm-Bonferroni across both probes).

| Signal (`queries/up_to_3_spectra.parquet`, `N = 2,052` `S_sel` mols) | Standalone `ΔNLL` (`NP_eq`: `S` / `S*`) | `ΔNLL_⊥(B_full, native, S)` [95% scaf CI] | `ΔNLL_⊥(B_full, rank-norm, S)` [95% scaf CI] | `ΔNLL_⊥(B_spec, native, S)` [95% scaf CI] | 20-Knockoff (`q95` / pass) | `1 - R²_nl(B_full)` | `P1` / `P2` / `P3_blind` / `P3_stereo` | `gate_stage0.go` (`p_holm`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`censor_neg_ev_up3`** | `+0.1355` / `-0.0737` | **`-0.00091 [-0.00201, +0.00001]`** | `+0.00114 [-0.00184, +0.00430]` | `+0.00107 [-0.00520, +0.00685]` | `+0.00125` / **FAIL** | `0.8884` | FAIL / PASS / PASS / PASS | **`False`** (`1.000`) |
| **`raw_1bond_cov_up3`** | `+0.1965` / `+0.0008` | **`-0.00154 [-0.00461, +0.00090]`** | `+0.00303 [-0.00344, +0.00958]` | `+0.00005 [-0.00497, +0.00496]` | `+0.00111` / PASS | `0.8144` | FAIL / PASS / PASS / PASS | **`False`** (`1.000`) |

- **Per-dataset `censor_neg_ev_up3` `ΔNLL_⊥(B_full, native, S)`:** `enveda_0_4 = -0.00069`, `public_np_0_4 = -0.00113`, `gnps_0_4 = +0.00006`, `timsbench = -0.00016` (and `S*` on `B_full` native = `-0.00107 [-0.00247, +0.00021]`).
- **Purity details (`censor_neg_ev_up3`):**
  - `P1` (`S*` donor-centering, `470/2,052` unmatched): paired `ΔNLL(S - S_null) = -0.00091 [-0.00201, +0.00001]` (**FAIL**).
  - `P2` Twin-Swap `T`: `public_np_0_4` (`n = 124` pairs) = **`+0.3350 [+0.2092, +0.4847]` (PASS)**; `gnps_0_4` (`n = 491`) = `+0.0883 [+0.0630, +0.1418]` (PASS); `enveda_0_4` (`n = 1`) / `timsbench` (`n = 0`) = `INCONCLUSIVE_LOW_SUPPORT`.
  - `P3` `S(c | ∅)`: `AUC = 0.5000` (`[0.0, 0.0]` minus 0.5, **PASS**).
  - `P3` `Stereo_inv` (recomputed from `strip_stereo(smi)` across all `155,856` rows): `max_abs_diff = 0.0`, `0` rows `>= 1e-4` (**PASS**).

---

## 6. Authoritative GO / NO-GO Recommendation for Track D (`F6-PeakSeq-Censor`)

**Recommendation: `NO_GO` for Stage 1 GPU allocation (PARK / RESERVE).**

1. **Task 4 apples-to-apples gate failed cleanly:** Once restricted to `queries/up_to_3_spectra.parquet` matching `dev04_cube`, neither `censor_neg_ev_up3` (`-0.00091 nats` native, `+0.00114` rank-normal vs knockoff `q95 = +0.00125`, `P1 FAIL`) nor `raw_1bond_cov_up3` (`-0.00154 nats` native, `P1 FAIL`) adds positive residual signal over `B_full` (`gate_stage0.go = False`, `p_holm = 1.0`). The earlier `+0.00620` lift was entirely an `up_to_16_spectra` vs `up_to_3_spectra` confound.
2. **Preserve Tasks 1–3 as physical reserve evidence:** The replicate censoring model (`0.8343` val ROC-AUC, `0.0122` ECE), true chemical cascade CMI (`+0.891/+0.998` bits beyond descending-mass sorting), and 2nd-order close-isomer co-occurrence lift (`+0.0149` AUC) are genuine physical effects. However, without a zero-CU residual win on `up_to_3_spectra` over `B_full`, Track D should NOT consume Stage 1 GPU CU ahead of higher-leverage tracks.
