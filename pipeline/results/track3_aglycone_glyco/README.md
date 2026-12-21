# Experiment W1-D (`exp-w1-aglycone-glyco`): Aglycone-Cut GLACIER v2 Forward Simulation & Widened Glycoside Analogue Window

- **Branch:** `exp-w1-aglycone-glyco`
- **Track:** Track 3 (0-CU CPU-only experiment, Deep Research Idea #3)
- **Baseline:** Frozen `wave_d_s4_t1a` on `dev04_cube` (`np_0_4 noref = 0.7025`, `np_cho = 0.6322`, `np_chno = 0.8692`, `enveda_0_4 = 0.8353`, `timsbench = 0.9118`, `dev_pubchem_only = 0.7009`)
- **Verdict:** **NOT KEPT / `INCONCLUSIVE`** on official `judge.py cube --tier dev04` across all three variants (Part A alone, Part B alone, and Part A+B combined).
  - **Part A (`A_exc35_pi`)**: `noref np_0_4 = +0.0007 [-0.0009, +0.0023]`, `np_cho = +0.0010 [-0.0013, +0.0033]`, `enveda_0_4 = -0.0025 [-0.0089, +0.0015]`, `timsbench = +0.0000` (`nolib np_cho_heavy_gt348 = +0.0045 [+0.0007, +0.0091]`, `np04_mw_ge450 = +0.0058 [+0.0006, +0.0127]`, `np04_glyco_ans = +0.0078 [-0.0018, +0.0183]`).
  - **Part B (`B_dir_any`)**: `noref np_0_4 = +0.0007 [+0.0000, +0.0019]`, `np_cho = +0.0011 [+0.0000, +0.0028]`, `enveda_0_4 = +0.0000`, `timsbench = +0.0000` (`np04_glyco_ans = +0.0036 [+0.0000, +0.0092]`, `+5/-1` `noref`, `+4/-0` `twins`).
  - **Part A + Part B (`A_exc35_ctr + B_free_k`)**: `noref np_0_4 = +0.0006 [-0.0018, +0.0030]`, `np_cho = +0.0018 [-0.0011, +0.0048]`, `enveda_0_4 = +0.0035 [+0.0000, +0.0099]` (`+3/-0`), `timsbench = +0.0000` (`nolib np_cho = +0.0034 [-0.0009, +0.0080]`, `enveda_0_4 = +0.0060 [+0.0000, +0.0149]`, `np04_glyco_ans = +0.0074 [-0.0085, +0.0240]`).

## 1. Method & Coverage (`dev04_cube`, 0 CU)

1. **Deterministic RDKit Deglycosylation ([`pipeline/isomer_rank/aglycone_sim.py`](../../isomer_rank/aglycone_sim.py)):**
   - Identifies isolated non-fused, non-spiro pyranose/furanose sugar rings (excluding lactones) and cleaves O-/N-/C-glycosidic anomeric bonds to strip mono-, di-, tri-saccharide and acylated sugar chains.
   - Across `334,208` `dev04` shortlist rows (`264,360` unique SMILES):
     - `23,267` glycoside shortlist rows across `1,439` `dev04` molecules (`341` glycoside answers; `9,622` diglycoside/oligosaccharide rows with `ΔM > 200 Da`).
     - On `np_0_4`: `12,742` glycoside rows across `417` molecules (`212` glycoside answers, of which `110` have `ΔM > 200 Da`).
     - Unique deglycosylated aglycone SMILES simulated with native pos+neg `GLACIER v2` (`s3_arm3_v2.pt` + `s3_neg_v2.pt`) on CPU (`0 CU`, 10 cores, 284.3 s total): **`9,466` positive + `4,793` negative** at `20 eV` and `35 eV` (`timsTOF` token).
2. **Part A — Highest-CE Aglycone-Cut `GLACIER v2` Forward Simulation:**
   - Selects each molecule's highest-CE spectrum per polarity, slices peaks `<= M_aglycone_ion ± 1.5 Da` (testing both inclusive and exclusive of the aglycone ion), and scores `0.5 * cos + 0.5 * ent`.
   - Unlike same-energy transplant (`0.03–0.09` cosine in `glycoside_literature_search.md`), highest-CE aglycone-cut `GLACIER v2` achieves `0.46–0.49` mean hybrid similarity on Enveda glycosides (`0.34–0.35` inclusive / `0.29` exclusive across all `NP04` glycoside answers vs `0.15–0.18` on decoys) and genuine orthogonality to intact-molecule `g2_hybrid` (`r = 0.601–0.755` vs `0.88–0.998` in `glacier-v2-peak-physics`).
   - Centered strictly within each molecule's glycoside shortlist candidates (non-glycosides = `0.0`, molecules with `< 2` distinct aglycones = `0.0`) so glycoside vs non-glycoside class bias is strictly zero.
3. **Part B — Opt-In Widened Glycoside Analogue Window ([`pipeline/isomer_rank/analogue.py`](../../isomer_rank/analogue.py)):**
   - Added strictly opt-in `window_da` and `extra_shifts_da` parameters to `AnalogueIndex.search`/`find` (default `WINDOW_DA = 200.0` remains 100% bit-for-bit unchanged, verified by all 48 `test_analogue.py` archive-parity tests).
   - Deglycosylated all `274,785` library structures (`5,078` library glycosides) and ran widened search (`window_da=360.0` + `GLYCOSIDE_SHIFTS_DA` up to `486 Da`) + direct aglycone-cut reference library matching strictly respecting `hide_noref.parquet` (zero self-spectrum leakage).
   - Coverage on `212` `NP04` glycoside answers (strict `noref`): `wide_ag_exact_k > 0` on `150/212` (`70.8%`, `mean_ans=0.3660` vs `mean_dec=0.1127`), `direct_ag_lib_any > 0` on `168/212` (`79.2%`, `mean_ans=0.5626` vs `mean_dec=0.2194`).

## 2. Official `judge.py cube --tier dev04` Results (Strict 5-Fold OOF, `w >= 0`, `0%` Shrinkage)

Records: [`judge_cube_dev04_part_a.json`](judge_cube_dev04_part_a.json), [`judge_cube_dev04_part_b.json`](judge_cube_dev04_part_b.json), [`judge_cube_dev04_part_ab.json`](judge_cube_dev04_part_ab.json), [`oof_weights.json`](oof_weights.json).

### Part A Alone (`A_exc35_pi`, OOF mean `w = 7.6`, Verdict: `INCONCLUSIVE`)

| Slice | `noref` Diff (95% CI) | `twins` Diff (95% CI) | `nolib` Diff (95% CI) |
|---|---|---|---|
| `np_0_4` (1,029) | `+0.0007 [-0.0009, +0.0023]` | `+0.0007 [-0.0002, +0.0020]` | `+0.0016 [-0.0003, +0.0039]` |
| `enveda_0_4` (168) | `-0.0025 [-0.0089, +0.0015]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [-0.0089, +0.0089]` |
| `timsbench` (17) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho` (717) | `+0.0010 [-0.0013, +0.0033]` | `+0.0011 [-0.0002, +0.0029]` | `+0.0024 [-0.0005, +0.0056]` |
| `np_chno` (277) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho_heavy_gt348` (382) | `+0.0019 [-0.0003, +0.0041]` | `+0.0007 [-0.0008, +0.0024]` | **`+0.0045 [+0.0007, +0.0091]`** |
| `dev_pubchem_only` (501) | `+0.0008 [-0.0000, +0.0018]` | `+0.0008 [+0.0000, +0.0019]` | `+0.0008 [-0.0000, +0.0018]` |
| `np04_glyco_ans` (212) | `+0.0031 [-0.0044, +0.0108]` | `+0.0034 [-0.0011, +0.0096]` | `+0.0078 [-0.0018, +0.0183]` |
| `np04_mw_ge450` (264) | `+0.0020 [-0.0009, +0.0052]` | `+0.0007 [-0.0014, +0.0030]` | **`+0.0058 [+0.0006, +0.0127]`** |

### Part B Alone (`B_dir_any`, OOF mean `w = 0.25`, Verdict: `INCONCLUSIVE`)

| Slice | `noref` Diff (95% CI) | `twins` Diff (95% CI) | `nolib` Diff (95% CI) |
|---|---|---|---|
| `np_0_4` (1,029) | `+0.0007 [+0.0000, +0.0019]` | `+0.0007 [+0.0000, +0.0018]` | `+0.0007 [+0.0000, +0.0019]` |
| `enveda_0_4` (168) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `timsbench` (17) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho` (717) | `+0.0011 [+0.0000, +0.0028]` | `+0.0010 [+0.0000, +0.0026]` | `+0.0011 [+0.0000, +0.0028]` |
| `np_chno` (277) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho_heavy_gt348` (382) | `+0.0007 [-0.0000, +0.0018]` | `+0.0005 [+0.0000, +0.0014]` | `+0.0007 [-0.0000, +0.0018]` |
| `dev_pubchem_only` (501) | `+0.0005 [-0.0001, +0.0013]` | `+0.0005 [+0.0000, +0.0013]` | `+0.0011 [-0.0001, +0.0033]` |
| `np04_glyco_ans` (212) | `+0.0036 [+0.0000, +0.0092]` | `+0.0032 [+0.0000, +0.0088]` | `+0.0036 [+0.0000, +0.0094]` |

### Part A + Part B Combined (`A_exc35_ctr + B_free_k`, OOF mean `w = [10.4, 13.6]`, Verdict: `INCONCLUSIVE`)

| Slice | `noref` Diff (95% CI) | `twins` Diff (95% CI) | `nolib` Diff (95% CI) |
|---|---|---|---|
| `np_0_4` (1,029) | `+0.0006 [-0.0018, +0.0030]` | `+0.0001 [-0.0022, +0.0024]` | `+0.0017 [-0.0015, +0.0052]` |
| `enveda_0_4` (168) | `+0.0035 [+0.0000, +0.0099]` | `+0.0030 [+0.0000, +0.0089]` | `+0.0060 [+0.0000, +0.0149]` |
| `timsbench` (17) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho` (717) | `+0.0018 [-0.0011, +0.0048]` | `+0.0011 [-0.0017, +0.0040]` | `+0.0034 [-0.0009, +0.0080]` |
| `np_chno` (277) | `-0.0024 [-0.0072, +0.0000]` | `-0.0024 [-0.0072, +0.0000]` | `-0.0024 [-0.0072, +0.0000]` |
| `np_cho_heavy_gt348` (382) | `+0.0017 [-0.0033, +0.0068]` | `+0.0004 [-0.0041, +0.0050]` | `+0.0047 [-0.0032, +0.0128]` |
| `dev_pubchem_only` (501) | `+0.0016 [-0.0005, +0.0044]` | `+0.0015 [-0.0005, +0.0043]` | `+0.0014 [-0.0008, +0.0043]` |
| `np04_glyco_ans` (212) | `+0.0020 [-0.0101, +0.0138]` | `-0.0003 [-0.0120, +0.0106]` | `+0.0074 [-0.0085, +0.0240]` |
| `np04_mw_ge450` (264) | `+0.0030 [-0.0023, +0.0089]` | `+0.0021 [-0.0029, +0.0077]` | `+0.0074 [-0.0030, +0.0184]` |

## 3. Mechanistic Diagnosis: Why the Ceiling Is `~+0.001–0.003` on `wave_d_s4_t1a`

1. **The physics is genuinely real:** On the `30` `NP04` glycoside molecules where `wave_d_s4_t1a` (`nolib`) ranks a different-aglycone rival above the true answer, `A_exc35` prefers the true answer over the wrong Top-1 rival in **`23/30` (`76.7%`)** of cases, and Part A yields a statistically significant **`+0.0045 [+0.0007, +0.0091]`** on `np_cho_heavy_gt348` (`nolib`) and **`+0.0058 [+0.0006, +0.0127]`** on `MW >= 450 Da` (`nolib`).
2. **Hard structural ceiling on `wave_d_s4_t1a`:** Unlike the 21 Nov `0.420` vendor set studied in `glycoside_literature_search.md`, `wave_d_s4_t1a` (`ens4 + GLACIER v2 pos+neg + FLARE v1+v2 + frag_v2/loss_v2/ana`) already scores **`0.7988` MRR** on `NP04` glycosides (`nolib`) — **`+0.0456` higher** than the overall `NP04` average (`0.7532`):
   - `146 / 212` (`68.9%`) are already Place 1.
   - `32 / 212` (`15.1%`) fail to a rival with the **exact same aglycone** (sugar stereoisomer / attachment site / linkage — unreachable by any aglycone-level scorer).
   - Only **`30 / 212`** (`14.2%`, or **`2.9%` of `NP04`**) fail to a rival with a different aglycone (plus `4` non-glycoside Top-1s).
3. **Conclusion:** **NOT KEPT (`INCONCLUSIVE`).** Even though aglycone-cut `GLACIER v2` forward simulation and widened glycoside analogue matching produce clean, positive directional signal on heavy CHO glycosides (`+0.0045` to `+0.0078` on target slices), the small remaining diff-aglycone glycoside failure pool (`30/1,029` `NP04` molecules) caps overall `np_0_4` / `np_cho` lift at `+0.0006–+0.0018` `noref` (`+0.0017–+0.0034` `nolib`), well below the `+0.010 np_cho` Track 3 gate.
