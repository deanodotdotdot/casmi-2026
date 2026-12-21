# Wave 9 W9-D — Track 1 Order Hygiene: Analogue Contamination, Tautomer Canonicalization, `t1a_v2` Cutoff OOF & Prior Hygiene (Ideas #49 and #50)

**Overall Verdict:** **DROP** (no sub-idea passes an incremental natural-product `dev04` order gate on top of `wave_d_s4_t1a_v2_t1c`; **one optional pure-hygiene candidate `49a` (`e180_exclude`)** yields a small statistically significant `dev_0_4` / `gnps_0_4` lift `+0.0006 [+0.0001, +0.0014]` with `+0.0000` on `enveda_0_4` and `-0.0000` on `np_0_4`, massively beats matched random controls, and removes `42.39%` of `AnalogueIndex` spectra).
**Production Files Modified:** None (`0` edits outside `pipeline/results/track1_w9d_analogue_prior/`).
**Compute:** `0` GPU CUs (CPU only, `<= 4` cores under `nice -n 10`, `OMP_NUM_THREADS=1`). **CASMI reads:** `0`.

---

## Executive Summary

All six sub-ideas were evaluated incrementally on top of **`wave_d_s4_t1a_v2_t1c`** (`dev04`, `3,370` molecules, `10,000`-rep paired bootstrap 95% CIs, seed `20261128`) AND via official `judge.py cube --tier dev04` against frozen `wave_d_s4_t1a`.

| Sub-Idea | Hypothesis | Primary Incremental Delta vs `wave_d_s4_t1a_v2_t1c` (`dev04`) | Gate / Control Outcome | Verdict |
|---|---|---|---|---|
| **#49a** | Exclude (or `>=0.90` gate) synthetic `e180_only_keys.npy` (`180,650` keys, `42.39%` usable spectra) from `AnalogueIndex` (`an=1.8607`) | `np_0_4 noref` **`-0.0000 [-0.0000, +0.0000]`** (`+0/-1`); `enveda_0_4` **`+0.0000`**; `dev_0_4 noref` **`+0.0006 [+0.0001, +0.0014]`** (`+15/-7`); `dev_0_4 twins` **`+0.0004 [+0.0000, +0.0010]`**; `dev_pubchem_only noref` **`+0.0027 [-0.0001, +0.0067]`** (`+5/-3`) | **Massively beats matched random-key-mask controls** (`rand_s0`: `dev_nr -0.0037`, `np_nr -0.0041`; `rand_s1`: `dev_nr -0.0023`, `np_nr -0.0023`) and shrinks `AnalogueIndex` by `42.39%`, but `0` NP lift (`np_0_4 -0.0000`) | **INCONCLUSIVE** (optional index hygiene) |
| **#49b** | Tautomer canonicalization (`structures.standardize_smiles`) for `AnalogueIndex` & shortlist Morgan FPs (`np_0_4`) | `taut_only`: `np_0_4 noref` **`+0.0007 [-0.0009, +0.0022]`** (`+14/-5`), `enveda_0_4` `+0.0004`, `np_0_4 twins` `+0.0005`. Combined with `49a`: `np_0_4 noref` **`+0.0006 [-0.0009, +0.0022]`** | Non-significant (`95% CI` spans 0) and prohibitive online RDKit `TautomerEnumerator` cost (`509.2s` on 4 cores for `125,422` SMILES ≈ `16 ms/SMILES`) | **DROP** |
| **#49c** | Strict 5-fold OOF check of `t1a_v2` unweighted `library_cutoff` in `{0.75, 0.77, 0.78, 0.79}` | OOF: `np_0_4 noref` **`+0.0010 [+0.0000, +0.0024]`**, `enveda_0_4 twins` **`-0.0060 [-0.0149, +0.0000]`** (`4/5` folds select `0.75`). Fixed `0.79`: `np_nr +0.0069`, **`np_hrt -0.0022`**, **`env_tw -0.0060`** | Fails OOF stability (`4/5` folds pick `0.75`); fixed `0.78`/`0.79` fail BOTH `np_hrt >= -0.0015` AND `env_tw >= -0.0030`; fixed `0.77` sits on `env_tw = -0.0030` boundary and fails `4/5` train folds | **DROP** |
| **#50a** | Patent-spam hygiene (`w_patent in {0.0, 0.25, 0.50}` globally or when `pmid_count == 0`, `lambda <= 0.0143`, `0%` spectral shrinkage) | `patent_w0.0`: `np_0_4 noref` **`-0.0031 [-0.0055, -0.0011]`** (`+2/-28`), `enveda_0_4` **`-0.0077`**, `dev_pubchem_only` `-0.0016`, `np_rare_both` `-0.0005`. `patent_pmid0_w0.0`: exact **`+0.0000`** (`+0/-0`) | Global patent discounting significantly harms `np_0_4` & `enveda_0_4`; `pmid==0` discounting is a no-op; 5-fold OOF selects `baseline` in **`5/5` folds** | **DROP** |
| **#50b** | `ANNOTATION_FLAGS` hygiene: removing `in_norman` (and `drugbank` when `~in_coconut & ~in_taxonomy`) | `drop_norman` & `drop_norman_drugbank`: exact **`+0.0000 [+0.0000, +0.0000]`** (`+0/-0`) across every `dev04` slice (`np_0_4`, `enveda_0_4`, `dev_pubchem_only`, `np_rare_both`) | Exact no-op: only `2 / 786,615` candidates on `enveda` and `0–1 / 113,423` on `timsbench` flip (`0` dev04 answers have `in_norman` as sole flag); `npflag` (`30x`) already suppresses non-COCONUT/taxonomy annotated rows | **DROP** |
| **#50c** | Shortlist top-100 recall diagnostic of `npobt_before_shortlist` (`stage.py:506-516`) | Real `dev04`: `enveda_0_4 0.9881`, `np_0_4 0.9776`, `np_rare_both 1.0000` (all **`+0.0000`**, `+0/-0`); `dev_pubchem_only +0.0020` (`+1/-0`). Pseudo-rare counterfactual: `np_0_4 -0.0019` (`+0/-2`) | Neutral on real `dev04` and negligible (`-0.0019`, 2 mols) under worst-case `is_obtainable=False` counterfactual; keep `npobt_before_shortlist=true` | **DIAGNOSTIC (KEEP AS-IS)** |

---

## 1. Idea #49a — `e180_only_keys.npy` Contamination & Masking in `AnalogueIndex`

- **Script & records:** [exp49a_e180_mask.py](exp49a_e180_mask.py), [exp49a_e180_mask.json](exp49a_e180_mask.json), official [judge_cube_dev04_49a_e180_exclude_vs_t1a.json](judge_cube_dev04_49a_e180_exclude_vs_t1a.json) vs [judge_cube_dev04_t1a_v2_t1c_vs_t1a.json](judge_cube_dev04_t1a_v2_t1c_vs_t1a.json).
- **Baseline parity:** Exact machine-epsilon match (`max_abs_diff = 2.22e-16` across all 4 `dev04` datasets against `base_candidates.parquet["raw_ana"]`).
- **Contamination in `AnalogueIndex`:** `e180_only_keys.npy` accounts for **`180,650 / 274,785` (`65.74%`)** of reference keys and **`808,154 / 1,906,393` (`42.39%`)** of usable `AnalogueIndex` spectra. In baseline `dev04` shifted analogue lists:
  - `enveda_0_4`: `38.16%` of top-100 shifted analogues, `20.83%` of top-5 shifted, `12.50%` of top-1 shifted (`37.5%` of molecules have an `e180` key in top-5 shifted).
  - `timsbench`: `42.16%` of top-100 shifted, `15.29%` of top-5 shifted, `11.76%` of top-1 shifted (`41.2%` in top-5).
  - `public_np_0_4`: `18.82%` of top-100 shifted, `6.23%` of top-5 shifted, `3.71%` of top-1 shifted.
  - `gnps_0_4`: `32.62%` of top-100 shifted, `17.10%` of top-5 shifted, `10.98%` of top-1 shifted.
- **Paired diffs vs `wave_d_s4_t1a_v2_t1c` (mandatory matched random-key-mask controls remove the exact same `42.39%` usable spectrum share: `rand_ctrl_s0` `808,188` specs, `rand_ctrl_s1` `808,154` specs):**

| Variant | Mode | `np_0_4` | `enveda_0_4` | `dev_pubchem_only` | `dev_0_4` |
|---|---|---|---|---|---|
| **`e180_exclude`** | `nolib` | `-0.0000 [-0.0000, +0.0000]` (+0/-1) | `+0.0000` (+0/-0) | `+0.0027 [-0.0001, +0.0067]` (+5/-3) | **`+0.0006 [+0.0001, +0.0014]`** (+15/-7) |
| **`e180_exclude`** | `noref` | `-0.0000 [-0.0000, +0.0000]` (+0/-1) | `+0.0000` (+0/-0) | `+0.0027 [-0.0001, +0.0067]` (+5/-3) | **`+0.0006 [+0.0001, +0.0014]`** (+15/-7) |
| **`e180_exclude`** | `twins` | `-0.0000 [-0.0000, +0.0000]` (+0/-1) | `+0.0000` (+0/-0) | `+0.0014 [-0.0003, +0.0040]` (+4/-2) | **`+0.0004 [+0.0000, +0.0010]`** (+14/-6) |
| **`e180_hg090`** | `noref` | `-0.0000 [-0.0000, +0.0000]` (+0/-1) | `+0.0000` (+0/-0) | `+0.0027 [-0.0001, +0.0067]` (+5/-3) | **`+0.0006 [+0.0001, +0.0014]`** (+15/-7) |
| `rand_ctrl_s0` | `noref` | `-0.0041 [-0.0090, +0.0007]` (+38/-46) | `-0.0085 [-0.0223, +0.0032]` | `-0.0067 [-0.0128, -0.0014]` (+12/-21) | `-0.0037 [-0.0059, -0.0017]` (+68/-126) |
| `rand_ctrl_s1` | `noref` | `-0.0023 [-0.0069, +0.0023]` (+38/-42) | `-0.0097 [-0.0225, +0.0001]` | `-0.0030 [-0.0079, +0.0014]` (+8/-20) | `-0.0023 [-0.0044, -0.0003]` (+74/-125) |

- **Interpretation & optional wiring:** Natural-product candidates (`np_0_4`) have low Morgan Tanimoto to synthetic Enamine `e180` molecules, so `top3` pooling already ignores `e180` analogues on `np_0_4` (`+0/-1`, `-0.0000`). On `gnps_0_4` and `dev_pubchem_only`, however, synthetic/PubChem-only distractors share scaffolds with `e180`, so excluding `e180` cleanly lifts `dev_0_4` (`+0.0006` `noref`, `+0.0004` `twins`) while eliminating `42.39%` of `AnalogueIndex` RAM and search rows. If the coordinator wishes to wire `49a` as pure index hygiene/speedup (not an NP lift), the exact two files to edit are `pipeline/isomer_rank/analogue.py` (optional `exclude_keys` mask in `AnalogueIndex.__init__`) and `pipeline/isomer_rank/stage.py` (forwarding `e180_exclude_keys` when opted in via `pipeline/config.py`).

---

## 2. Idea #49b — Tautomer Canonicalization in `AnalogueIndex`

- **Script & record:** [exp49b_tautomer_fp.py](exp49b_tautomer_fp.py), [exp49b_tautomer_fp.json](exp49b_tautomer_fp.json).
- **Scope & cost:** Evaluated on all `np_0_4` datasets (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`; `44,084` unique analogue keys, `84,310` unique shortlist SMILES, `125,422` union SMILES). `3,207 / 44,084` (`7.27%`) of analogue keys changed Morgan FP after `structures.standardize_smiles`, taking **`509.2s`** on 4 CPU cores (~`16 ms/SMILES` single-core).
- **Paired diffs vs `wave_d_s4_t1a_v2_t1c`:**
  - `taut_only`: `np_0_4 nolib/noref` **`+0.0007 [-0.0009, +0.0022]`** (`+14/-5`), `enveda_0_4` `+0.0004 [+0.0000, +0.0012]` (`+2/-0`), `timsbench` `+0.0000`, `public_np_0_4` `+0.0007 [-0.0012, +0.0026]`, `np_0_4 twins` `+0.0005 [-0.0011, +0.0020]` (`+10/-5`).
  - `taut_plus_e180_exclude` & `taut_plus_e180_hg090`: `np_0_4 noref` **`+0.0006 [-0.0009, +0.0022]`** (`+14/-7`), `np_0_4 twins` `+0.0004 [-0.0011, +0.0020]` (`+10/-7`).
- **Verdict:** **DROP** — non-significant (`95% CI` spans zero) and prohibitive online inference latency.

---

## 3. Idea #49c — Strict 5-Fold OOF Check of `t1a_v2` Unweighted `library_cutoff`

- **Script & records:** [exp49c_cutoff_oof.py](exp49c_cutoff_oof.py), [exp49c_cutoff_oof.json](exp49c_cutoff_oof.json), official [judge_cube_dev04_49c_cut077_vs_t1a.json](judge_cube_dev04_49c_cut077_vs_t1a.json) and [judge_cube_dev04_49c_cut079_vs_t1a.json](judge_cube_dev04_49c_cut079_vs_t1a.json).
- **Fixed cutoffs vs `wave_d_s4_t1a_v2_t1c` (`cut=0.75`):**

| Cutoff | `np_0_4 noref` | `np_0_4 twins` | `np_0_4 has_ref_twins` | `enveda_0_4 noref` | `enveda_0_4 twins` | `dev_0_4 twins` | Gate (`np_tw>=-.0015`, `np_hrt>=-.0015`, `env_tw>=-.0030`) |
|---|---|---|---|---|---|---|---|
| `0.76` | `+0.0010` | `-0.0007` | `-0.0008` | `+0.0018` | `+0.0000` | `-0.0001` | Pass (tiny `+0.0010`) |
| `0.77` | `+0.0032 [+0.001, +0.006]` | `+0.0008` | `+0.0004` | `+0.0018` | `-0.0030` | `+0.0003` | Boundary (`env_tw = -0.002976`; fails `4/5` train folds) |
| `0.78` | `+0.0050 [+0.002, +0.008]` | `-0.0012` | **`-0.0019`** | `+0.0058` | **`-0.0060`** | `+0.0000` | **FAIL** (`np_hrt` & `env_tw`) |
| `0.79` | `+0.0069 [+0.004, +0.010]` | `-0.0015` | **`-0.0022`** | `+0.0122` | **`-0.0060`** | `+0.0002` | **FAIL** (`np_hrt` & `env_tw`) |
| `0.80` | `+0.0086 [+0.005, +0.013]` | **`-0.0017`** | **`-0.0024`** | `+0.0122` | **`-0.0060`** | `+0.0008` | **FAIL** (all three) |

- **Strict 5-fold OOF (`{0.75, 0.77, 0.78, 0.79}`):** Folds `0, 2, 3, 4` select **`0.75`** (all higher cutoffs violate `env_tw >= -0.0030` or `np_hrt >= -0.0015` on training folds); only fold `1` selects `0.79`, suffering held-out `env_tw = -0.0294` and `np_hrt = -0.0051`. OOF aggregate: `np_0_4 noref +0.0010 [+0.0000, +0.0024]`, `enveda_0_4 twins -0.0060 [-0.0149, +0.0000]`. **Verdict: DROP** (keep `library_cutoff=0.75`).

---

## 4. Idea #50 — Prior Hygiene (`50a` Patent-Spam, `50b` `ANNOTATION_FLAGS`, `50c` `npobt_before_shortlist`)

- **Scripts & records:** [exp50ab_prior_hygiene.py](exp50ab_prior_hygiene.py), [exp50ab_prior_hygiene.json](exp50ab_prior_hygiene.json), [exp50c_shortlist_recall.py](exp50c_shortlist_recall.py), [exp50c_shortlist_recall.json](exp50c_shortlist_recall.json), official [judge_cube_dev04_50a_patent_w0_vs_t1a.json](judge_cube_dev04_50a_patent_w0_vs_t1a.json).
- **Graveyard compliance:** `lambda <= 0.0143` everywhere, `0.0%` spectral-to-prior shrinkage, `0` vendor/collection boosts.
- **(50a) Patent-spam hygiene:** `patent_count > 0 & pmid_count == 0` occurs at virtually identical rates in candidates (`1.78%`) and answers (`1.64%`), while answers have much higher `mean(log1p(patent_count))` (`4.001` vs `0.241`).
  - Global discounting (`patent_w0.0` / `0.25` / `0.50`): significantly **harms** `np_0_4 noref` (`-0.0031 [-0.0055, -0.0011] (+2/-28)` at `w=0.0`; `-0.0018` at `0.25`; `-0.0017` at `0.50`), `enveda_0_4` (`-0.0077`), `dev_pubchem_only` (`-0.0016`), `np_0_4 twins` (`-0.0015`), and `np_rare_both` (`-0.0005`).
  - `pmid_count == 0` discounting (`patent_pmid0_w0.0 / 0.25 / 0.50`): exact `+0.0000` (`+0/-0`) on `np_0_4`, `enveda_0_4`, `np_rare_both`.
  - Strict 5-fold OOF selects `baseline` in **`5/5` folds**. **Verdict: DROP.**
- **(50b) `ANNOTATION_FLAGS` hygiene:** Full-candidate `prior` parity verified on `enveda_natural_products` (`max_abs_diff = 3.79e-7`) and `timsbench_plant_standards` (`3.01e-7`). Removing `in_norman` flips only `2 / 786,615` candidates on `enveda` and `0 / 113,423` on `timsbench` (`0` dev04 answers have `in_norman` as sole flag); adding `drugbank` flips `2` and `1` respectively. Both variants produce exact **`+0.0000 [+0.0000, +0.0000]`** (`+0/-0`) across every `dev04` slice. **Verdict: DROP.**
- **(50c) `npobt_before_shortlist` recall diagnostic:** Over `dev04_cube` (`shortlist=100`), toggling `npobt_before_shortlist` (`True` vs `False`) produces **zero** recall change on real `enveda_0_4` (`0.9881`), `timsbench` (`1.0000`), `public_np_0_4` (`0.9751`), `np_0_4` (`0.9776`), `np_low_pmid_le2` (`1.0000`), `np_non_obt` (`0.9309`), `np_rare_both` (`1.0000`), and `dev_0_4` (`0.9059`, `+1/-1`), with `+0.0020` (`+1/-0`) on `dev_pubchem_only`. Under the worst-case `rare_view.md` pseudo-rare counterfactual (`is_obtainable=False` for every answer), `npobt_before_shortlist=True` loses only `2 / 1,029` (`-0.0019`) on `np_0_4` and `1 / 1,375` (`-0.0007`) on `dev_low_pmid_le2`. **Verdict: DIAGNOSTIC (keep `npobt_before_shortlist=true`).**

---

## 5. Official `judge.py cube --tier dev04` Summary (vs Frozen `wave_d_s4_t1a`)

| Record | Mode | `np_0_4` | `enveda_0_4` | `timsbench` | `np_cho` | `np_chno` | `dev_pubchem_only` | `dev_0_4` |
|---|---|---|---|---|---|---|---|---|
| `t1a_v2_t1c` (baseline) | `noref` | `+0.0157 [+0.0104, +0.0215]` | `+0.0237` | `+0.0000` | `+0.0174` | `+0.0132` | `+0.0020` | `+0.0074` |
| `49a_e180_exclude` | `noref` | `+0.0157 [+0.0104, +0.0215]` | `+0.0237` | `+0.0000` | `+0.0174` | `+0.0132` | `+0.0047` | `+0.0080` |
| `49c_cut077` | `noref` | `+0.0189 [+0.0132, +0.0251]` | `+0.0255` | `+0.0000` | `+0.0213` | `+0.0150` | `+0.0042` | `+0.0092` |
| `49c_cut079` | `noref` | `+0.0226 [+0.0164, +0.0291]` | `+0.0359` | `+0.0000` | `+0.0258` | `+0.0170` | `+0.0055` | `+0.0117` |
| `50a_patent_w0` | `noref` | `+0.0126 [+0.0068, +0.0188]` | `+0.0161` | `-0.0098` | `+0.0140` | `+0.0111` | `+0.0004` | `+0.0059` |
| `t1a_v2_t1c` (baseline) | `twins` | `+0.0017 [-0.0033, +0.0066]` | `+0.0055` | `+0.0000` | `+0.0029` | `-0.0012` | `-0.0089` | `+0.0006` |
| `49a_e180_exclude` | `twins` | `+0.0017 [-0.0033, +0.0066]` | `+0.0055` | `+0.0000` | `+0.0029` | `-0.0012` | `-0.0075` | `+0.0011` |
| `49c_cut077` | `twins` | `+0.0025 [-0.0029, +0.0081]` | `+0.0026` | `+0.0000` | `+0.0041` | `+0.0006` | `-0.0097` | `+0.0009` |
| `49c_cut079` | `twins` | `+0.0002 [-0.0061, +0.0064]` | `-0.0004` | `+0.0000` | `+0.0008` | `+0.0006` | `-0.0129` | `+0.0008` |
| `50a_patent_w0` | `twins` | `+0.0002 [-0.0051, +0.0054]` | `+0.0051` | `+0.0000` | `+0.0009` | `-0.0014` | `-0.0101` | `-0.0003` |

---

## Proposed `graveyard.jsonl` Entries (for integrator)

```json
{"id": "w9d-analogue-tautomer-fp-03dec", "date": "2026-12-03", "track": "track1", "idea": "#49b", "verdict": "DROP", "reason": "Tautomer canonicalization (structures.standardize_smiles) of AnalogueIndex and shortlist Morgan FPs on np_0_4 gives +0.0007 [-0.0009, +0.0022] (+14/-5) noref and +0.0005 twins (+0.0006 with e180_exclude) while adding ~16 ms/SMILES online RDKit TautomerEnumerator latency (509.2s on 4 cores for 125,422 SMILES).", "record": "pipeline/results/track1_w9d_analogue_prior/README.md"}
{"id": "w9d-t1av2-cutoff-oof-03dec", "date": "2026-12-03", "track": "track1", "idea": "#49c", "verdict": "DROP", "reason": "Strict 5-fold OOF check of t1a_v2 unweighted library_cutoff in {0.75, 0.77, 0.78, 0.79} on wave_d_s4_t1a_v2_t1c selects 0.75 in 4/5 folds (OOF np_0_4 noref +0.0010, enveda_0_4 twins -0.0060 < -0.0030); fixed 0.78/0.79 fail both np_0_4 has_ref_twins (-0.0019/-0.0022 < -0.0015) and enveda_0_4 twins (-0.0060 < -0.0030).", "record": "pipeline/results/track1_w9d_analogue_prior/README.md"}
{"id": "w9d-patent-norman-prior-hygiene-03dec", "date": "2026-12-03", "track": "track1", "idea": "#50", "verdict": "DROP", "reason": "Zeroing/discounting patent_count globally harms np_0_4 noref (-0.0031 [-0.0055, -0.0011], enveda -0.0077) and 5-fold OOF selects baseline in 5/5 folds; pmid==0 patent discounting is an exact no-op (+0.0000); removing in_norman/drugbank from ANNOTATION_FLAGS is an exact no-op (+0.0000, only 2/786,615 enveda candidates flip because npflag 30x already suppresses non-COCONUT/taxonomy rows); npobt_before_shortlist is neutral on real dev04 shortlist recall (+0.0000 np_0_4, -0.0019 pseudo-rare).", "record": "pipeline/results/track1_w9d_analogue_prior/README.md"}
```
