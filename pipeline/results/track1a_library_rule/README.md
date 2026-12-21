# Track 1A: Safer Hard-Promotion Library Rule (`wave_d_s4_t1a`)

*Branch: `exp-t1a-library-safe` · Date: 1 December 2026 · Verdict: **`KEEP`** (dev folds `0–4`; 0 CASMI files read; 0 GPU allocated).*

## 1. Hypothesis & Mechanism

On `wave_d_s4` (dev folds `0–4`), the reference library's wrong promotions cost **`-0.0866`** on `np_0_4`, **`-0.1195`** on `np_both_polarities`, **`-0.1032`** on `np_cho`, and **`-0.1378`** on `enveda_light_le348`. Diagnostic inspection of all promoted candidates (`diagnose_library.py`) revealed three distinct false-promotion mechanisms:

1. **Noisy `0.70–0.75` entropy band:** `24.7%` of false promotions (`27.6%` on light `<=348 Da`) sit in `[0.70, 0.75)` vs. only `9.6%` of true `twins` hits.
2. **Sparse 2–3 matched-peak hits:** `best_mp < 4` accounts for `11.6%` of false promotions vs. `3.8%` of true hits (`3.1×` enrichment).
3. **Cross-polarity contradictions ignored by pure `max`:** `67.5%` of false promotions have visible reference spectra in **both** `+` and `-` polarities (median weaker-polarity similarity `0.579` vs. `0.708` for true hits). Pure `max` promotes a candidate even when the opposite polarity strongly contradicts it.

**Rule (`pipeline/profiles/wave_d_s4_t1a.json`):** Keep the hard S5 promotion structure (`continuous-library-26nov`), zero candidate-score gating (`library-score-gate-17nov`), and `0%` ranking-weight shrinkage, with three clean declarative options in `pipeline/config.py`:
- `library_cutoff = 0.75` (default `None` → `score.CUTOFF = 0.70` unchanged)
- `library_min_matched = 4` (existing option, default `2` unchanged)
- `library_polarity_blend = 0.75` (default `1.0` → pure `max` unchanged): when a candidate has visible reference matches in **both** positive and negative query polarities, combines them as `0.75 * max(pos, neg) + 0.25 * min(pos, neg)`. Single-polarity candidates are untouched.

Note: `library_tie_band = 0.05` was ablated and **rejected** because it hurt `enveda_0_4` in `twins` (`-0.0106`).

## 2. Official Judge Results (Dev Folds `0–4`, 10,000-Rep Paired Bootstrap)

### Full `dev04` (`3,370` molecules across all 4 dev datasets)
Run via official `judge.py cube --tier dev04` calling production `library_match.library_matches` ([`t1a_cube_hook.py`](t1a_cube_hook.py), record [`judge_cube_dev04.json`](judge_cube_dev04.json)):
- **Verdict:** **`KEEP`** (`NP04 noref +0.0358 with 95% CI [+0.0279, +0.0439] > 0 and all guards pass`)

| Mode / Slice | N | `wave_d_s4` | `wave_d_s4_t1a` | Paired Diff | 95% CI | Better / Worse | Top-1 | Roadmap 1A Gate |
|---|---:|---:|---:|---:|---|---|---:|---|
| **`noref` `np_0_4`** | 1,029 | 0.6666 | 0.7025 | **`+0.0358`** | `[+0.0279, +0.0439]` | `+116 / -0` | `549 → 596` | `>= +0.005` **PASS (7.2×)** |
| **`noref` `enveda_0_4`** | 168 | 0.7916 | 0.8353 | **`+0.0437`** | `[+0.0238, +0.0664]` | `+20 / -0` | `114 → 124` | Guard **PASS** |
| **`noref` `enveda_light_le348`** | 79 | 0.7741 | 0.8349 | **`+0.0608`** | `[+0.0281, +0.0981]` | `+13 / -0` | `51 → 57` | `>= +0.015` **PASS (4.1×)** |
| **`noref` `timsbench`** | 17 | 0.8382 | 0.9118 | **`+0.0735`** | `[+0.0000, +0.1912]` | `+2 / -0` | `12 → 14` | Guard **PASS** |
| **`noref` `public_np_0_4`** | 844 | 0.6383 | 0.6718 | **`+0.0335`** | `[+0.0253, +0.0421]` | `+94 / -0` | `423 → 458` | — |
| **`noref` `gnps_0_4`** | 2,341 | 0.6119 | 0.6199 | **`+0.0080`** | `[+0.0057, +0.0104]` | `+72 / -0` | `1208 → 1235` | — |
| **`noref` `dev_0_4`** | 3,370 | 0.6286 | 0.6451 | **`+0.0165`** | `[+0.0136, +0.0195]` | `+188 / -0` | `1757 → 1831` | — |
| **`noref` `dev_pubchem_only`** | 501 | 0.6976 | 0.7009 | **`+0.0033`** | `[+0.0003, +0.0070]` | `+4 / -0` | `304 → 307` | Guard **PASS** |
| **`noref` `np_cho`** | 717 | 0.5883 | 0.6322 | **`+0.0440`** | `[+0.0339, +0.0548]` | `+103 / -0` | `309 → 348` | CI > 0 **PASS** |
| **`noref` `np_chno`** | 277 | 0.8499 | 0.8692 | **`+0.0193`** | `[+0.0090, +0.0313]` | `+13 / -0` | `214 → 222` | `>= -0.003` **PASS** |
| **`noref` `np_both_polarities`** | 511 | 0.6422 | 0.6986 | **`+0.0564`** | `[+0.0429, +0.0711]` | `+86 / -0` | `247 → 283` | CI > 0 **PASS** |
| **`twins` `np_0_4`** | 1,029 | 0.7850 | 0.7848 | **`-0.0002`** | `[-0.0089, +0.0088]` | `+55 / -37` | `725 → 726` | `>= -0.003` **PASS** |
| **`twins` `enveda_0_4`** | 168 | 0.9296 | 0.9289 | **`-0.0006`** | `[-0.0165, +0.0147]` | `+2 / -3` | `151 → 151` | — |
| **`twins` `timsbench`** | 17 | 1.0000 | 1.0000 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `17 → 17` | — |
| **`twins` `gnps_0_4`** | 2,341 | 0.6492 | 0.6509 | **`+0.0017`** | `[-0.0014, +0.0047]` | `+49 / -13` | `1343 → 1351` | — |
| **`nolib` `dev_0_4`** | 3,370 | 0.6781 | 0.6781 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `2009 → 2009` | 0% weight change |

Fold-by-fold `np_0_4` (`noref`) gains are positive on all 5 dev folds: `[+0.0279, +0.0313, +0.0482, +0.0194, +0.0539]`.

### Live End-to-End `stage.run` + `judge.py dirs` Parity (`timsbench_plant_standards`)
Run live via [`run_live_dev04.py`](run_live_dev04.py) (`spectra` → `formula` → `formula_rank` → `formula_to_isomer` → `isomer_rank` with `profile="wave_d_s4"` vs `profile="wave_d_s4_t1a"` and `extra_hides` for `noref`/`twins`/`nolib`), judged by `judge.py dirs` ([`judge_dirs_timsbench.json`](judge_dirs_timsbench.json)):
- **Verdict:** **`KEEP`**
- **Exact parity with `judge_cube_dev04.json`:** `noref` `0.8382 → 0.9118 (+0.0735, +2/-0, T1 12→14; promoted 6→2)`, `twins` `1.0000 → 1.0000 (+0.0000)`, `nolib` `0.9412 → 0.9412 (+0.0000)`.
- Full-box live `stage.run` across all 3,370 dev04 molecules (15M candidates + GLACIER CPU misses) was not run end-to-end on CPU (~5–6h) because `wave_d_s4_t1a` leaves all pre-library stages and `nolib` bit-for-bit identical (`+0.0000`).

## 3. Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`, Single Read, Zero Tuning)

Cleared by independent reviewer `rev-t1a-premerge` (`VERDICT: PASS` at commit `70be813f`, recorded in [`reviewer_pass_record.md`](reviewer_pass_record.md)). Run live via [`run_casmi_external.py`](run_casmi_external.py) (`wave_d_s4` vs `wave_d_s4_t1a`, `noref`/`twins`/`nolib`), judged by `judge.py dirs --casmi-locked` ([`judge_casmi_external.json`](judge_casmi_external.json)):

| Dataset / Mode / Stratum | N | `wave_d_s4` | `wave_d_s4_t1a` | Paired Diff | 95% CI | Better / Worse | Top-1 |
|---|---:|---:|---:|---:|---|---|---:|
| **`casmi2022_transfer` `noref` `all`** | 467 | 0.5148 | 0.5202 | **`+0.0054`** | `[+0.0016, +0.0102]` | `+12 / -0` | `185 → 188` |
| **`casmi2022_transfer` `noref` `unseen_noref_annotated` (key171)** | 171 | 0.5546 | 0.5614 | **`+0.0068`** | `[+0.0008, +0.0164]` | `+7 / -0` | `71 → 72` |
| **`casmi2022_transfer` `noref` `unseen_noref_pubchem_only`** | 201 | 0.3677 | 0.3702 | **`+0.0025`** | `[+0.0000, +0.0075]` | `+1 / -0` | `51 → 52` |
| **`casmi2022_transfer` `twins` `all`** | 467 | 0.5308 | 0.5333 | **`+0.0026`** | `[-0.0013, +0.0071]` | `+10 / -2` | `197 → 198` |
| **`casmi2022_transfer` `twins` `has_ref_twins`** (`library-score-gate-17nov` check) | 94 | 0.8310 | 0.8262 | **`-0.0049`** | `[-0.0173, +0.0022]` | `+2 / -2` | `74 → 73` |
| **`casmi2022_transfer` `nolib` `all`** | 467 | 0.5326 | 0.5326 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `196 → 196` |
| **`casmi2017` `noref` `all`** | 164 | 0.6779 | 0.6984 | **`+0.0205`** | `[+0.0080, +0.0353]` | `+14 / -0` | `91 → 96` |
| **`casmi2017` `noref` `unseen_noref_annotated`** | 16 | 0.5546 | 0.5578 | **`+0.0031`** | `[+0.0000, +0.0094]` | `+1 / -0` | `6 → 6` |
| **`casmi2017` `twins` `all`** | 164 | 0.7857 | 0.7404 | **`-0.0454`** | `[-0.0770, -0.0165]` | `+6 / -13` | `116 → 106` |
| **`casmi2017` `twins` `has_ref_twins`** (`library-score-gate-17nov` check) | 144 | 0.8166 | 0.7646 | **`-0.0520`** | `[-0.0879, -0.0201]` | `+5 / -13` | `108 → 98` |
| **`casmi2017` `nolib` `all`** | 164 | 0.7251 | 0.7251 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `102 → 102` |

**Interpretation:** On `casmi2022_transfer` (natural products), `wave_d_s4_t1a` gains cleanly in BOTH `noref` (`+0.0054`, key171 `+0.0068`, `0` harmed) AND `twins` (`+0.0026`), with `has_ref_twins` flat within noise (`-0.0049`, `+2/-2`). On `casmi2017` (where 144/164 molecules have reference spectra, predominantly legacy QTOF/Orbitrap), `noref` gains `+0.0205` (`+14/-0`, T1 `91→96`) while `has_ref_twins` drops `-0.0520` (`+5/-13`, T1 `108→98`), reflecting the tighter `0.75` / `min_matched=4` / polarity-blend threshold on older cross-instrument spectra.

## 4. External Library Audit (`ExtLib`)

See [`extlib_audit.md`](extlib_audit.md). `build/isomer_rank/reference/` already includes all 24 NIST-free `YES_ORDER` public external libraries from `clean/sources.py`; remaining uningested sources on disk (`plant_metabolite_library`, `luebeck_ms2`, `clead` CID) offer minimal clean natural-product yield, so an `ExtLib` rebuild is not recommended for Wave 2.

## 5. Files Changed & Tests

- Code & config: `pipeline/config.py`, `pipeline/deploy/notebook.py`, `pipeline/isomer_rank/library_match.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/isomer_rank/stage.py`, `pipeline/profiles/wave_d_s4_t1a.json`.
- Tests: `pipeline/tests/test_library_safe_rule.py`; `scripts/run_tests.sh full` → **`878 passed, 11 skipped, 0 failed`**.
- Records & scripts: `pipeline/results/track1a_library_rule/{README.md,extlib_audit.md,reviewer_pass_record.md,judge_cube_dev04.json,judge_dirs_timsbench.json,judge_casmi_external.json,t1a_cube_hook.py,diagnose_library.py,prototype_rules.py,run_live_dev04.py,run_casmi_external.py}`.
- No external non-git artifacts required (zero new checkpoints or caches).
