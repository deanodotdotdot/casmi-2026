# Wave 14-2 T18 (`E08`): `max(15 ppm, 2 mDa)` Mass-Tolerance & `M2`-Subformula-Validated Library Peak Matching

- **Branch:** `exp-w14-t18-lib-15ppm-m2` · **Track:** `track1` · **Compute:** `0 CU` (local CPU, `61.78 s` library matching / `71.87 s` total script across 9 arms on full `dev04`; **0 CASMI reads**, **0 `boardsim_ac sealed_1_3` reads**)
- **Baseline:** Shipped `wave_d_s4_t1a_v2_t1c` library matching (`library_mode="fragment_max"`, `library_metric="entropy"`, `cross_adduct=True`, `min_matched_peaks=4`, `polarity_blend=0.75`, `min_linear_cosine=0.50`, `lib_cutoff=0.75`, `light_lib_cutoff=0.80`, `e180_high_gate_cutoff=0.90`, flat `TOL_DA=0.01`, `m2_subformula_filter=False`)
- **Verdict:** **`DROP`** (Kill Rule triggered cleanly on strict 5-fold nested OOF)

---

## 1. Hypothesis & Implementation

We hypothesized that upgrading `library_match.py` from legacy flat `10 mDa` (`50 ppm` at `m/z 200`) to `timsTOF`-accurate `max(tol_ppm, 2 mDa)` relative-ppm peak matching plus candidate-formula `M2`-subformula peak validation (bypassing `[M+Na]+` and `[M+K]+` per `PG-02`) would eliminate chimeric Orbitrap CHO false promotions on `noref` without regressing `twins` library recall.

We implemented opt-in Numba-JIT support in [`pipeline/isomer_rank/cosine.py`](../../isomer_rank/cosine.py) and [`pipeline/isomer_rank/library_match.py`](../../isomer_rank/library_match.py):
- `tol_ppm: float = 0.0, tol_floor_da: float = 0.002`: when `tol_ppm == 0.0` (default), dispatches to the untouched legacy `TOL_DA = 0.01` kernels (`0.0` bit-exact diff); when `tol_ppm > 0.0`, matches peaks within `max(tol_ppm * 1e-6 * max(mz1, mz2), tol_floor_da)` using an exact O(na + nb) two-pointer window.
- `m2_subformula_filter: bool = False`: deduplicates `(spectrum, formula_key, adduct)` and retains only fragment peaks with `>= 1` valid `M2` subformula under the candidate's neutral formula and adduct, explicitly bypassing `[M+Na]+` and `[M+K]+` metal adducts (per `PG-02`).
- `unexplained_base_peak_guard: bool = False`: optional ablation arm that rejects a non-metal library match when the query spectrum's below-precursor base peak has no valid `M2` subformula, without stripping peaks from the spectrum.

All 6 unit tests in [`pipeline/tests/test_w14_t18_lib_15ppm_m2.py`](../../tests/test_w14_t18_lib_15ppm_m2.py) pass.

---

## 2. Strict 5-Fold Nested OOF Kill-Test (`dev04`, folds 0–4, `N = 3,370`)

Source JSON: [`oof_sweep_results.json`](oof_sweep_results.json) (paired directly against shipped `wave_d_s4_t1a_v2_t1c` library matching; 2,000 paired bootstrap resamples; `fold == "external_check"` excluded).

- **Outer-fold selections** (6-arm grid `tol_ppm in {10, 15, 20}` × `m2 in {False, True}`, maximizing inner `np_0_4 noref` subject to inner `enveda_0_4 twins >= -0.0010` and `timsbench >= 0.0000`, with baseline fallback):
  - Fold 0: `ppm20_m2off`
  - Folds 1, 2, 3, 4: `baseline_t1a_v2_t1c` (no grid arm cleared the `twins` non-regression constraints with positive `np_0_4 noref` gain)

| Mode | Slice | `N` | Nested OOF Delta | 95% Paired CI | Wins / Losses |
|---|---|---:|---:|---:|---:|
| `noref` | **`np_0_4`** | 1,029 | **`+0.000486`** | `[+0.000000, +0.001458]` | 1 / 0 |
| `noref` | `np_cho` | 717 | `+0.000697` | `[+0.000000, +0.002092]` | 1 / 0 |
| `noref` | **`enveda_0_4`** | 168 | **`+0.000000`** | `[+0.000000, +0.000000]` | 0 / 0 |
| `noref` | `timsbench` | 17 | `+0.000000` | `[+0.000000, +0.000000]` | 0 / 0 |
| `noref` | `public_np_0_4` | 844 | `+0.000592` | `[+0.000000, +0.001777]` | 1 / 0 |
| `noref` | `gnps_0_4` | 2,341 | `+0.000534` | `[+0.000036, +0.001211]` | 4 / 0 |
| `twins` | `np_0_4` | 1,029 | `-0.000405` | `[-0.001134, +0.000000]` | 0 / 2 |
| `twins` | `np_cho` | 717 | `-0.000581` | `[-0.001511, +0.000000]` | 0 / 2 |
| `twins` | **`enveda_0_4`** | 168 | **`-0.000992`** | `[-0.002976, +0.000000]` | 0 / 1 |
| `twins` | `timsbench` | 17 | `+0.000000` | `[+0.000000, +0.000000]` | 0 / 0 |
| `twins` | `public_np_0_4` | 844 | `-0.000296` | `[-0.000889, +0.000000]` | 0 / 1 |
| `twins` | `gnps_0_4` | 2,341 | `-0.000107` | `[-0.000605, +0.000249]` | 2 / 1 |

**Kill Rule Result:** `np_0_4 noref = +0.000486 < +0.0015` AND `enveda_0_4 noref = +0.000000 < +0.0015` -> **`DROP`** (stopped before `boardsim_ac` and `sealed_1_3`).

---

## 3. Full Per-Arm Sweep & Ablation Table (`dev04`, folds 0–4)

| Arm | `tol_ppm` | `M2` | `bp_guard` | `np_0_4 noref` | `np_cho noref` | `enveda_0_4 noref` | `timsbench noref` | `np_0_4 twins` | `enveda_0_4 twins` | `timsbench twins` | `dev04` Time (s) | ~400-mol Time (s) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_t1a_v2_t1c` | `0.0` (10 mDa) | False | False | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | `+0.00000` | 4.542 | 0.54 |
| `ppm10_m2off` | `10.0` | False | False | `+0.00547` | `+0.00716` | `+0.01071` | `+0.00000` | `-0.00960` | `-0.00992` | `-0.02941` | 3.989 | 0.47 |
| `ppm15_m2off` | `15.0` | False | False | `+0.00183` | `+0.00263` | `+0.00129` | `+0.00000` | `-0.00669` | `-0.00397` | `+0.00000` | 3.984 | 0.47 |
| `ppm20_m2off` | `20.0` | False | False | `+0.00097` | `+0.00139` | `+0.00000` | `+0.00000` | `-0.00348` | `-0.00099` | `+0.00000` | 4.151 | 0.49 |
| `ppm10_m2on` | `10.0` | True | False | `-0.00653` | `-0.00832` | `-0.00714` | `+0.00000` | `-0.00569` | `-0.00569` | `+0.00000` | 9.728 | 1.15 |
| `ppm15_m2on` | `15.0` | True | False | `-0.00697` | `-0.00976` | `-0.00794` | `+0.00000` | `+0.00068` | `+0.00893` | `+0.00000` | 10.021 | 1.18 |
| `ppm20_m2on` | `20.0` | True | False | `-0.00713` | `-0.01000` | `-0.00694` | `+0.00000` | `+0.00201` | `+0.00496` | `+0.00000` | 9.901 | 1.17 |
| `ppm15_m2on_bpguard` | `15.0` | True | True | `-0.00486` | `-0.00674` | `-0.00794` | `+0.00000` | `-0.00105` | `+0.00893` | `+0.00000` | 9.768 | 1.15 |
| `ppm15_m2off_bpguard` | `15.0` | False | True | `+0.00313` | `+0.00449` | `+0.00129` | `+0.00000` | `-0.00681` | `-0.00397` | `+0.00000` | 5.698 | 0.67 |

*(~400-mol time scaled linearly from measured full-cube library-matching runtime across `3,390` molecules with candidates in `base_candidates.parquet` out of `3,402` cube molecules / `3,370` folds 0–4 molecules across both `noref` + `twins`; single-mode 400-mol runtime is half that.)*

---

## 4. Why It Failed

1. **Tightening library peak tolerance (`10–15 ppm`) directly trades `noref` precision against `twins` recall:** Cross-instrument fragment `m/z` calibration offsets between Bruker timsTOF queries and public Orbitrap/Q-TOF reference spectra regularly exceed `10–15 ppm`. `10 ppm` loses `-0.00992` on `enveda_0_4 twins` and `-0.02941` on `timsbench twins`; `15 ppm` still loses `-0.00397` on `enveda_0_4 twins` (`-0.00669` on `np_0_4 twins`); and `20 ppm` barely clears `enveda_0_4 twins >= -0.0010` (`-0.00099`) while gaining only `+0.00097` on `np_0_4 noref` (`+0.00000` on `enveda_0_4 noref`).
2. **Pre-filtering peaks by `M2` subformula validity actively hurts `noref` (`-0.0065` to `-0.0100` on `np_0_4` / `np_cho`):** Stripping unassigned rearrangement/noise peaks from both query and reference spectra before spectral-entropy normalization shrinks the intensity denominator and deletes *mismatching* peaks, which inflates entropy similarity for wrong isomers sharing common generic CHO fragments and increases false promotions on `noref`.
3. **The non-destructive `unexplained_base_peak_guard` ablation (`m2=False`)** avoids this denominator-inflation failure (`+0.00313` `np_0_4 noref`, `+0.00449` `np_cho noref` at `15 ppm`, `+4` wins / `0` losses vs `ppm15_m2off`), confirming the diagnosis, but still inherits the `-0.00397` `enveda_0_4 twins` loss from `15 ppm` matching. Note that `unexplained_base_peak_guard` was not tested standalone at `tol_ppm=0.0` (flat `10 mDa`) or `20 ppm`, so the graveyard rule below specifically covers tightening tolerance to `10–20 ppm` and destructive `M2` peak filtering rather than ruling out a standalone base-peak guard.

---

## 5. Proposed `graveyard.jsonl` Entry (For Integrator)

```json
{"id": "w14-t18-lib-15ppm-m2-05dec", "date": "2026-12-05", "track": "track1", "idea": "E08 / T18: Upgrade library_match.py from flat 10 mDa to max(10-20 ppm, 2 mDa) tolerance plus candidate-formula M2 subformula peak filtering (metal adducts bypassed)", "verdict": "DROP", "evidence": "0-CU strict 5-fold nested OOF on dev04 (N=3,370, 0 CASMI reads, 0 sealed_1_3 reads, paired vs shipped wave_d_s4_t1a_v2_t1c): OOF np_0_4 noref = +0.000486 [+0.000000, +0.001458] (< +0.0015 kill gate), enveda_0_4 noref = +0.000000 [+0.000000, +0.000000], enveda_0_4 twins = -0.000992, timsbench = +0.000000 (4/5 outer folds fell back to baseline). Full-dev04 sweep: ppm10_m2off gains +0.00547 np_0_4 noref but loses -0.00992 enveda_0_4 twins and -0.02941 timsbench twins; ppm15_m2off gains +0.00183 np_0_4 noref but loses -0.00397 enveda_0_4 twins; ppm20_m2off gains only +0.00097 np_0_4 noref (+0.00000 enveda_0_4 noref) at -0.00099 enveda_0_4 twins; M2 peak filtering loses -0.00653 to -0.00713 on np_0_4 noref (-0.00832 to -0.01000 on np_cho noref) across all tolerances.", "why_failed": "Tightening library peak tolerance to 10-15 ppm breaks true cross-instrument (timsTOF vs public Q-TOF/Orbitrap) twins matches due to fragment m/z calibration drift, while stripping M2-unassigned peaks before entropy normalization shrinks the denominator and erases mismatching peaks, inflating entropy similarity on wrong isomers and increasing false noref promotions.", "rule": "Keep shipped flat 10 mDa tolerance (tol_ppm=0.0) and m2_subformula_filter=False in library_match.py; do not tighten library peak matching below 20 ppm or strip unassigned peaks prior to entropy normalization.", "ref": "pipeline/results/w14_t18_lib_15ppm_m2/README.md"}
```
