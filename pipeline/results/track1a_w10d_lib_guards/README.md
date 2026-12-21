# Wave 10 W10-D — Track 1A Library Guards Inside Hard S5 Promotion (Ideas #67 and #68)

**Verdicts:** **DROP (#67)** and **DROP (#68)** — both ideas fail their strict 5-fold OOF incremental gates on top of `wave_d_s4_t1a_v2_t1c` (both with and without the W9-G `metasci_clean.parquet` overlay). Production files (`pipeline/isomer_rank/library_match.py`, `pipeline/config.py`, etc.) remain 100% untouched.
**Compute:** `0` GPU CUs (CPU only, `<= 4` threads under `nice -n 10`). **CASMI reads:** `0`.

---

## Executive Summary

Both ideas were evaluated incrementally on top of **`wave_d_s4_t1a_v2_t1c`** (`library_mode=fragment_max, library_metric=entropy, library_min_matched=4, library_cutoff=0.75, library_light_cutoff=0.80 <=350 Da, library_polarity_blend=0.75, library_min_linear_cosine=0.50, e180 high_gate=0.90, batch_delta_net=true`) and verified with the W9-G **`metasci_clean.parquet`** reference overlay (`846` timsTOF spectra, all null CE), using strict 5-fold OOF selection, 10,000-rep paired bootstrap 95% CIs, matched negative controls, and official `judge.py cube --tier dev04` records against `wave_d_s4_t1a`.

| Idea | Hypothesis | Strict 5-Fold OOF vs `wave_d_s4_t1a_v2_t1c` | Gate / Control Outcome | Verdict |
|---|---|---|---|---|
| **#67** | Energy-matched reference blending (`w_ce * sim_max_all_ce + (1 - w_ce) * sim_max_matched_ce`, leaving null-CE / unmatched refs bit-exact) | `np_0_4 noref` **`+0.0006 [+0.0000, +0.0018]`** (`+2/-0`), `np_0_4 twins` **`-0.0017 [-0.0039, +0.0000]`**, `np_0_4 has_ref_twins` **`-0.0019 [-0.0044, +0.0000]`**, `enveda_0_4 twins` **`+0.0000`**, `nolib` **`+0.0000`** exact | Fails `np_0_4 noref >= +0.0035` AND `has_ref_twins >= -0.0015`; even strongest fixed cell (`w0.65_d15`) only reaches `+0.0016` `np_nr` while losing `-0.0050` `np_hrt`; random-CE control gets `+0.0036` `np_nr` (proving FPs are not driven by CE mismatch) | **DROP** |
| **#68** | Same-formula distinct-scaffold `k`-th isomer library promiscuity guard (`Morgan r=2, 2048b Tanimoto < 0.85`, `eff_cutoff = max(base, min(0.88, lib_kth + margin))`, zero score/prior input) | `np_0_4 noref` **`+0.0023 [+0.0011, +0.0037]`** (`+14/-0`), `np_0_4 twins` **`-0.0021 [-0.0047, +0.0003]`**, `np_0_4 has_ref_twins` **`-0.0023 [-0.0054, +0.0003]`**, `enveda_0_4 twins` **`-0.0030 [-0.0089, +0.0000]`**, `nolib` **`+0.0000`** exact | Fails all 3 DROP thresholds (`np_nr < +0.0030`, `np_tw < -0.0015`, `np_hrt < -0.0015`); `k=2` destroys `enveda_0_4 twins` (`-0.0060` to `-0.0206`) because true twins share high similarity with distinct-scaffold regioisomers, while `k=3` caps `np_0_4 noref` at `+0.0007` to `+0.0009` | **DROP** |

---

## 1. Idea #67 — Energy-Matched Reference Blending

- **Script & records:** [exp67_ce_blend.py](exp67_ce_blend.py), [exp67_ce_blend.json](exp67_ce_blend.json), official [judge_cube_dev04_67_w085_d15_vs_t1a.json](judge_cube_dev04_67_w085_d15_vs_t1a.json).
- **Collision energy coverage:**
  - Reference (`combined.parquet`): `1,992,612 / 2,235,970` (`89.1%`) finite positive `collision_energy_ev` (`1,515,007` single-CE, `477,605` stepped/multi-CE); `metasci_clean.parquet`: `0 / 846` (`0.0%`, all null -> bit-for-bit untouched).
  - Query (`dev04`): `enveda_natural_products` `100.0%` (`432/432`), `public_natural_products` `79.3%` (`6,733/8,488`), `timsbench_plant_standards` `0.0%` (`0/44`, bit-exact untouched), `gnps_timstof_stress` `0.0%` (`0/16,255`, bit-exact untouched).
- **Fixed-grid results (`mean_ce`, `|mean(CE_q) - mean(CE_r)| <= delta_ce`) vs `wave_d_s4_t1a_v2_t1c`:**

| Cell | `np_0_4 noref` | `np_0_4 twins` | `np_0_4 has_ref_twins` | `enveda_0_4 noref` | `enveda_0_4 twins` | `dev_0_4 noref` |
|---|---|---|---|---|---|---|
| `w0.65_d15` | `+0.0016 [+0.000, +0.003]` | `-0.0045 [-0.008, -0.001]` | `-0.0050 [-0.009, -0.001]` | `+0.0018 [+0.000, +0.005]` | `-0.0020 [-0.009, +0.003]` | `+0.0005` |
| `w0.75_d15` | `+0.0013 [+0.000, +0.003]` | `-0.0029 [-0.006, +0.000]` | `-0.0032 [-0.007, +0.000]` | `+0.0008 [+0.000, +0.002]` | `-0.0020 [-0.009, +0.003]` | `+0.0004` |
| `w0.85_d15` | `+0.0013 [+0.000, +0.003]` | `-0.0014 [-0.004, +0.001]` | `-0.0016 [-0.004, +0.001]` | `+0.0008 [+0.000, +0.002]` | `+0.0010 [+0.000, +0.003]` | `+0.0004` |
| `w0.65_d20` | `+0.0013 [+0.000, +0.003]` | `-0.0035 [-0.007, +0.000]` | `-0.0039 [-0.008, +0.000]` | `+0.0003 [+0.000, +0.001]` | `+0.0010 [-0.008, +0.010]` | `+0.0004` |
| `w0.75_d20` | `+0.0013 [+0.000, +0.003]` | `-0.0029 [-0.006, +0.000]` | `-0.0032 [-0.007, +0.000]` | `+0.0003 [+0.000, +0.001]` | `-0.0020 [-0.009, +0.003]` | `+0.0004` |
| `w0.85_d20` | `+0.0013 [+0.000, +0.003]` | `-0.0014 [-0.004, +0.001]` | `-0.0016 [-0.004, +0.001]` | `+0.0003 [+0.000, +0.001]` | `+0.0010 [+0.000, +0.003]` | `+0.0004` |

- **Strict 5-fold OOF (`mean_ce`, 4/5 folds select `baseline`, fold 0 selects `w0.85_d15`):**
  - `np_0_4 noref`: **`+0.0006 [+0.0000, +0.0018]`** (`+2/-0`) — fails `< +0.0035`.
  - `np_0_4 twins`: **`-0.0017 [-0.0039, +0.0000]`** (`+0/-3`).
  - `np_0_4 has_ref_twins`: **`-0.0019 [-0.0044, +0.0000]`** (`+0/-3`) — fails `< -0.0015`.
  - `enveda_0_4 noref`: `+0.0000`, `enveda_0_4 twins`: `+0.0000`, `timsbench`: `+0.0000`, `np_cho noref`: `+0.0009 [+0.0000, +0.0026]`, `dev_pubchem_only noref`: `+0.0000`, `nolib`: `+0.0000` (exact).
- **Controls & sensitivity checks:**
  - **Stepped-interval CE (`interval_ce`):** OOF `np_0_4 noref = +0.0005`, `np_0_4 has_ref_twins = -0.0019` (same failure).
  - **Matched random-CE control (permuted finite reference CEs, seed 42):** Fixed `w0.65_d15` gets `np_0_4 noref +0.0036` (more than 2x higher than true CE matching's `+0.0016`!) with `np_0_4 has_ref_twins -0.0071`. This proves residual `wrong_library_promotion` FPs already match at closely matching nominal CEs, while cross-instrument CE calibration offsets (timsTOF eV vs Orbitrap HCD) cause nominal `±15–20 eV` blending to penalize true twins faster than impostors.
  - **MetaSci overlay (`wave_d_s4_t1a_v2_t1c + metasci_clean.parquet`):** Identical OOF verdict (`np_0_4 noref = +0.0006`, `np_0_4 has_ref_twins = -0.0019`, `enveda_0_4 twins = +0.0000`).
- **Official `judge.py cube --tier dev04` (`w0.85_d15` on `t1a_v2_t1c` vs `wave_d_s4_t1a`):**
  - `noref`: `np_0_4 +0.0170 [+0.0116, +0.0228]`, `enveda_0_4 +0.0245 [+0.0060, +0.0448]`, `timsbench +0.0000`, `np_cho +0.0193`, `dev_pubchem_only +0.0020`.
  - `twins`: `np_0_4 +0.0003 [-0.0053, +0.0057]`, `enveda_0_4 +0.0065 [-0.0004, +0.0163]`.

---

## 2. Idea #68 — Same-Formula Distinct-Scaffold `k`-th Isomer Library Promiscuity Guard

- **Script & records:** [exp68_promiscuity_guard.py](exp68_promiscuity_guard.py), [exp68_promiscuity_guard.json](exp68_promiscuity_guard.json), official [judge_cube_dev04_68_k2_m003_vs_t1a.json](judge_cube_dev04_68_k2_m003_vs_t1a.json).
- **Fixed-grid results (`distinct_t085`, Morgan r=2 2048-bit Tanimoto `< 0.85` deduplication) vs `wave_d_s4_t1a_v2_t1c`:**

| Cell | `np_0_4 noref` | `np_0_4 twins` | `np_0_4 has_ref_twins` | `enveda_0_4 noref` | `enveda_0_4 twins` | `dev_0_4 noref` |
|---|---|---|---|---|---|---|
| `k2_m0.03` | `+0.0036 [+0.002, +0.006]` | `-0.0019 [-0.005, +0.001]` | `-0.0021 [-0.006, +0.001]` | `+0.0043 [+0.000, +0.009]` | `-0.0060 [-0.015, +0.000]` | `+0.0043` |
| `k2_m0.05` | `+0.0046 [+0.002, +0.007]` | `-0.0042 [-0.009, -0.000]` | `-0.0047 [-0.010, -0.000]` | `+0.0072 [+0.000, +0.018]` | `-0.0206 [-0.038, -0.006]` | `+0.0050` |
| `k2_m0.08` | `+0.0057 [+0.003, +0.009]` | `-0.0044 [-0.009, -0.000]` | `-0.0049 [-0.010, -0.000]` | `+0.0082 [+0.001, +0.020]` | `-0.0206 [-0.038, -0.006]` | `+0.0058` |
| `k3_m0.03` | `+0.0007 [+0.000, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000 [+0.000, +0.000]` | `+0.0000 [+0.000, +0.000]` | `+0.0000 [+0.000, +0.000]` | `+0.0009` |
| `k3_m0.05` | `+0.0008 [+0.000, +0.002]` | `-0.0007 [-0.002, +0.000]` | `-0.0008 [-0.002, +0.000]` | `+0.0000 [+0.000, +0.000]` | `-0.0030 [-0.009, +0.000]` | `+0.0012` |
| `k3_m0.08` | `+0.0009 [+0.000, +0.002]` | `-0.0003 [-0.002, +0.001]` | `-0.0003 [-0.002, +0.001]` | `+0.0000 [+0.000, +0.000]` | `-0.0030 [-0.009, +0.000]` | `+0.0019` |

- **Strict 5-fold OOF (`distinct_t085`, selections `{'0': 'k2_m0.03', '1': 'k3_m0.08', '2': 'k3_m0.08', '3': 'k2_m0.03', '4': 'k3_m0.05'}`):**
  - `np_0_4 noref`: **`+0.0023 [+0.0011, +0.0037]`** (`+14/-0`) — fails `< +0.0030`.
  - `np_0_4 twins`: **`-0.0021 [-0.0047, +0.0003]`** (`+3/-7`) — fails `< -0.0015`.
  - `np_0_4 has_ref_twins`: **`-0.0023 [-0.0054, +0.0003]`** (`+3/-7`) — fails `< -0.0015`.
  - `enveda_0_4 noref`: **`+0.0033 [+0.0000, +0.0081]`** (`+3/-0`), `enveda_0_4 twins`: **`-0.0030 [-0.0089, +0.0000]`** (`+0/-1`).
  - `timsbench noref`: `+0.0000`, `np_cho noref`: `+0.0029 [+0.0013, +0.0048]`, `dev_pubchem_only noref`: `+0.0012 [+0.0000, +0.0033]`, `dev_0_4 noref`: `+0.0031 [+0.0021, +0.0043]`, `dev_0_4 twins`: `+0.0011 [-0.0001, +0.0024]`, `nolib`: `+0.0000` (exact).
- **Ablation & MetaSci overlay:**
  - **No-dedup ablation:** OOF `np_0_4 noref = +0.0016`, `np_0_4 twins = -0.0022`, `np_0_4 has_ref_twins = -0.0025`, `enveda_0_4 twins = -0.0060` (confirms Tanimoto `< 0.85` deduplication helps slightly, but distinct-scaffold regioisomers with Tanimoto `< 0.85` still trigger false demotion of true natural-product twins at `k=2`).
  - **MetaSci overlay:** OOF `np_0_4 noref = +0.0020 [+0.0009, +0.0033]`, `np_0_4 twins = -0.0021`, `np_0_4 has_ref_twins = -0.0023`, `enveda_0_4 twins = -0.0030`.
- **Official `judge.py cube --tier dev04` (`k2_m0.03` on `t1a_v2_t1c` vs `wave_d_s4_t1a`):**
  - `noref`: `np_0_4 +0.0193`, `enveda_0_4 +0.0280`, `timsbench +0.0000`, `np_cho +0.0219`.
  - `twins`: `np_0_4 -0.0002 [-0.0061, +0.0058]`, `enveda_0_4 -0.0004 [-0.0125, +0.0119]`, `enveda_light_le348 -0.0127 [-0.0316, +0.0000]`.

---

## Proposed `graveyard.jsonl` Entries (for integrator)

```json
{"id": "w10d-ce-matched-ref-blend-04dec", "date": "2026-12-04", "track": "track1", "idea": "#67", "verdict": "DROP", "reason": "Energy-matched reference blending (w_ce in {0.65,0.75,0.85} x delta_ce in {15,20} eV, null/unmatched refs bit-exact) fails strict 5-fold OOF on dev04 vs wave_d_s4_t1a_v2_t1c (np_0_4 noref +0.0006 [+0.0000,+0.0018] < +0.0035, np_0_4 has_ref_twins -0.0019 [-0.0044,+0.0000] < -0.0015; identical with MetaSci overlay and interval-CE matching). Random-CE control lifts np_0_4 noref more (+0.0036 vs +0.0016 at w0.65_d15), proving residual wrong_library_promotion FPs are not driven by CE mismatch while cross-instrument CE offsets penalize true twins.", "record": "pipeline/results/track1a_w10d_lib_guards/README.md"}
{"id": "w10d-kth-scaffold-promiscuity-guard-04dec", "date": "2026-12-04", "track": "track1", "idea": "#68", "verdict": "DROP", "reason": "Same-formula distinct-scaffold k-th isomer promiscuity guard (Morgan r=2 2048b Tanimoto<0.85, k in {2,3} x margin in {0.03,0.05,0.08}, zero score/prior) fails all 3 strict 5-fold OOF thresholds vs wave_d_s4_t1a_v2_t1c (np_0_4 noref +0.0023 [+0.0011,+0.0037] < +0.0030, np_0_4 twins -0.0021 < -0.0015, np_0_4 has_ref_twins -0.0023 < -0.0015, enveda_0_4 twins -0.0030; MetaSci overlay np_nr +0.0020, np_hrt -0.0023). At k=2 distinct-scaffold regioisomers demote true Enveda twins (-0.0060 to -0.0206); at k=3 np_0_4 noref caps at +0.0007..+0.0009.", "record": "pipeline/results/track1a_w10d_lib_guards/README.md"}
```
