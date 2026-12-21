# Wave 14-1 T07: `W13-C1` Per-Candidate Formula Tokenization (`#82` / `M11`) & Missing-Adduct Inference (`Probe 3`) Bugfixes

- **Branch:** `exp-w14-t07-w13c1-bugfixes` (from `main` `98230193`)
- **Track:** `track3`
- **Verdict:** **`KEEP`**
- **Compute:** `0.0 CU` local CPU only (`OMP_NUM_THREADS=1 nice -n 10`, `<= 4` MP workers)
- **CASMI & Leakage Lock:** `0` reads of `build/evaluation/casmi*`; `rescore_dev04_bugfixed.py` filters strictly to `dev04` folds `0..4` (`0` `external_check` rows read or written; regenerated `build/w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet`: `392,505` rows, `25,176,282` bytes, `sha256=7acc6051d11ce583ec6cf731badcf84272a8463b7be792c533594ad6384fa235`). Tuning strictly on `dev04_cube` and `boardsim_ac --split dev_2_3`. Single locked read of `boardsim_ac --split sealed_1_3 --sealed-confirm-locked` executed once on the final locked configuration (`w = 0.020`, `h1_frac = 0.25`; boardsim never enrolls `external_check`, so the single locked read is unchanged and was not re-run). The single locked external CASMI check is pending for central bundled verification in `T33`.
- **Backward Compatibility:** Both fixes are gated behind default-`False` keyword arguments (`per_candidate_formula: bool = False`, `infer_missing_adduct: bool = False`) in [scorer.py](../../subformula_ranker/scorer.py) and [tokenizer.py](../../subformula_ranker/tokenizer.py); default behavior is 100% bit-exact (`0.0` diff). In `scorer.py`, `infer_missing_adduct=True` gates on the model's full 51-entry adduct vocabulary (`encode_adduct_id(adduct) == UNKNOWN_ADDUCT_ID`) so valid non-tokenizer adducts like `[M]+` (id `13`) and `[2M+H]+` (id `10`) are never overwritten when a polarity hint is present. Exact `0%` prior shrinkage (`stdR == 1.000000`, `max_abs_std_ratio_err == 0.0`) with strict per-shortlist z-scoring of raw `h2` and `h1_bce`.

## 1. Measurement `M11` & `Probe 3` Root-Cause Audit

Script: [audit_m11_and_adducts.py](audit_m11_and_adducts.py) | Record: [m11_and_adduct_audit.json](m11_and_adduct_audit.json).

### Multi-Formula Shortlists (`#82` / `M11`)
Previously, `SubformulaRankerScorer.score_shortlist` resolved one neutral parent formula per molecule from Candidate `#0` and tokenized the query spectrum once against that single formula.

| Evaluation Set | Molecules | Multi-Formula Shortlists (`> 1` formula) | Max Formulas / Shortlist | `Cand #0 != Truth` Formula | `Cand #0 != Truth` (when truth in shortlist) |
|---|---:|---:|---:|---:|---:|
| **`dev04_cube` (all)** | `3,358` | **`2,442` (`72.72%`)** | `69` | **`1,073` (`31.95%`)** | **`1,017 / 2,952` (`34.45%`)** |
| — `enveda_natural_products` | `168` | `105` (`62.50%`) | — | `23` (`13.69%`) | `23 / 166` (`13.86%`) |
| — `timsbench_plant_standards` | `17` | `9` (`52.94%`) | — | `1` (`5.88%`) | `1 / 17` (`5.88%`) |
| — `public_natural_products` | `843` | `445` (`52.79%`) | — | `157` (`18.62%`) | `154 / 797` (`19.32%`) |
| — `gnps_timstof_stress` | `2,330` | `1,883` (`80.82%`) | — | `892` (`38.28%`) | `839 / 1,972` (`42.55%`) |
| **`boardsim_ac --split dev_2_3`** | `1,175` | **`929` (`79.06%`)** | `54` | **`422` (`35.91%`)** | **`404 / 1,025` (`39.41%`)** |

In addition, auditing formally charged candidate SMILES revealed **`3,861` unique charged shortlist SMILES (`4,484` rows across `1,521` `dev04` molecules, including `19` truth rows such as Enveda `ev-c6ebd07fd87f9eb2` `C31H47O6-`)** where RDKit's `CalcMolFormula` included a trailing `+`/`-` charge suffix that `parse_formula` rejected as `None` (producing all-zero parent counts and `0%` subformula coverage). Under `per_candidate_formula=True`, `SubformulaRankerScorer._get_smiles_formula(..., neutralize=True)` neutralizes charged SMILES via `rdMolStandardize.Uncharger` and strips any remaining trailing charge suffix for permanently charged quaternary ions so `parse_formula` always succeeds.

### Missing / `"nan"` Adducts (`Probe 3`)
On `dev04_cube`, `73` of `12,684` spectra — **100% of `timsbench_plant_standards` (`17/17` molecules, `73/73` spectra)** — have `adduct = "nan"`. Previously, `ADDUCT_TO_ID.get("nan", -1)` returned `-1`, causing `0%` subformula peak assignment (`0 / 2,052` peaks across all 17 `timsbench` molecules), `adduct_id = unknown`, and incorrect `polarity_id = 0` (negative mode).

With `infer_missing_adduct=True`, `infer_adduct_from_precursor` matches `precursor_mz - exact_mass(formula_str)` against the 10 `ADDUCT_LIST` carrier mass shifts within `max(15 ppm, 5 mDa)` (with polarity filtering/fallback when provided):
- **All 17 `timsbench_plant_standards` molecules:** assigned subformula peaks jump from **`0 / 2,052` (`0.0%`) -> `1,506 / 2,052` (`73.4%`)** ([rescore_diagnostic.json](rescore_diagnostic.json)).
- **Real `timsbench` regression molecule `ev-70f7877841ae4d90`** (`C11H6O3`, `precursor_mz = 187.039255`, `M_exact = 186.031694`):
  - Recovers **`[M+H]+`** and restores assigned subformula peak coverage from **`0 / 26` -> `19 / 26` (`73.1%`)**.
  - Eliminates the `2 -> 3` rank flip at `w = 0.020`, `0.030`, and `0.050` in both `noref` and `nolib` (stays Rank `2` through `w = 0.050`, and Rank `1` in `twins` across all weights `0.000..0.250`, raising the safe weight ceiling >3.3× from `0.015` to `0.050` on `ev-70f7877841ae4d90`).

## 2. `dev04_cube` Weight Curve Re-Check (`judge.py cube --tier dev04`)

Scripts: [rescore_dev04_bugfixed.py](rescore_dev04_bugfixed.py), [cube_hook.py](cube_hook.py), [eval_weight_curves.py](eval_weight_curves.py).
Records: [weight_curve_dev04_and_dev23.json](weight_curve_dev04_and_dev23.json), [judge_t07_locked_dev04.json](judge_t07_locked_dev04.json), [judge_old_at_locked_w_dev04.json](judge_old_at_locked_w_dev04.json).

Exact `judge.py cube` command for the locked configuration (`w = 0.020`, `h1_frac = 0.25`, strict shortlist z-scoring, `stdR == 1.000000`):
```bash
W13C1_T07_SCORES_PARQUET=build/w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet \
W13C1_WEIGHT=0.020 W13C1_H1_FRAC=0.25 \
.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 \
  --baseline wave_d_s4_t1a --preset wave_d_s4_t1a \
  --hook pipeline.results.w14_t07_w13c1_bugfixes.cube_hook:apply_w13c1_t07_varlock \
  --boot 2000 --no-log --out-json pipeline/results/w14_t07_w13c1_bugfixes/judge_t07_locked_dev04.json
```

### Incremental `noref` Delta vs No-`W13-C1` (`w = 0.000`, `wave_d_s4_t1a_v2_t1c`)

| Weight (`w`) | Arm | `enveda_0_4` | `timsbench` | `np_0_4` | `np_cho` | `gnps_0_4` | `dev_0_4` | `dev_pubchem_only` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0.015` | old | `+0.0000` | `+0.0000` | `+0.0001` | `+0.0001` | `+0.0009` | `+0.0006` | `+0.0024` |
| `0.015` | **T07 fixed** | `+0.0000` | `+0.0000` | `+0.0001` | `+0.0001` | `+0.0008` | `+0.0005` | `+0.0016` |
| `0.020` | old | `+0.0000` | `-0.0098` | `-0.0001` | `+0.0000` | `+0.0011` | `+0.0006` | `+0.0029` |
| **`0.020` (locked)** | **T07 fixed** | **`+0.0000`** | **`+0.0000`** | **`+0.0002`** | **`+0.0002`** | **`+0.0011`** | **`+0.0008`** | **`+0.0030`** |
| `0.030` | old | `+0.0000` | `-0.0098` | `-0.0005` | `-0.0005` | `+0.0015` | `+0.0009` | `+0.0044` |
| `0.030` | **T07 fixed** | `+0.0000` | `+0.0000` | `-0.0003` | `-0.0002` | `+0.0016` | `+0.0010` | `+0.0048` |
| `0.050` | old | `-0.0059` | `-0.0393` | `-0.0017` | `-0.0009` | `+0.0024` | `+0.0011` | `+0.0073` |
| `0.050` | **T07 fixed** | `-0.0059` | **`+0.0000`** | `-0.0010` | `-0.0007` | `+0.0025` | `+0.0013` | `+0.0073` |
| `0.150` | old | `-0.0088` | `-0.0393` | `-0.0052` | `-0.0060` | `+0.0053` | `+0.0020` | `+0.0170` |
| `0.150` | **T07 fixed** | `-0.0088` | `-0.0393` | **`-0.0026`** | **`-0.0022`** | `+0.0049` | **`+0.0026`** | **`+0.0183`** |
| `0.250` | old | `-0.0088` | `-0.0687` | `-0.0058` | `-0.0062` | `+0.0055` | `+0.0020` | `+0.0179` |
| `0.250` | **T07 fixed** | `-0.0118` | **`-0.0393`** | `-0.0052` | `-0.0051` | `+0.0045` | `+0.0015` | **`+0.0199`** |

### Locked `w = 0.020` Official Judge Readings (`judge_t07_locked_dev04.json` vs `judge_old_at_locked_w_dev04.json`)
- **Full-stack `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`:** **`KEEP`** (`np_0_4 noref +0.0158 [+0.0104, +0.0218]`, `enveda_0_4 +0.0237 [+0.0053, +0.0441]`, `timsbench +0.0000`; note this includes the already-shipped `t1a_v2 + t1c` stack over frozen `wave_d_s4_t1a`).
- **Incremental `T07 fixed` (`w = 0.020`) minus shipped `old` (`w = 0.015`):**
  - `noref`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, **`np_0_4 +0.0001`**, **`np_cho +0.0001`**, **`gnps_0_4 +0.0002`**, **`dev_0_4 +0.0002`**, **`dev_pubchem_only +0.0006`**.
  - `nolib`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, **`np_0_4 +0.0001`**, `np_cho +0.0000`, **`gnps_0_4 +0.0003`**, **`dev_0_4 +0.0003`**, **`dev_pubchem_only +0.0012`**.
  - `twins`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, **`np_0_4 +0.0001`**, `np_cho +0.0000`, **`gnps_0_4 +0.0001`**, **`dev_0_4 +0.0001`**, **`dev_pubchem_only +0.0006`**.
- **Incremental `T07 fixed` minus `old` at matched `w = 0.020`:**
  - `noref`: `enveda_0_4 +0.0000`, **`timsbench +0.0098`**, **`np_0_4 +0.0003`**, **`np_cho +0.0002`**, `gnps_0_4 +0.0000`, **`dev_0_4 +0.0002`**, **`dev_pubchem_only +0.0001`**.
  - `nolib`: `enveda_0_4 +0.0000`, **`timsbench +0.0098`**, **`np_0_4 +0.0003`**, **`np_cho +0.0002`**, `gnps_0_4 +0.0000`, **`dev_0_4 +0.0001`**, `dev_pubchem_only +0.0000`.
  - `twins`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, **`np_0_4 +0.0002`**, `np_cho +0.0000`, `gnps_0_4 +0.0000`, **`dev_0_4 +0.0001`**, `dev_pubchem_only +0.0000`.
- **High-weight PubChem-only regime (`w = 0.250`, relevant to T08 conditional weighting):** `T07 fixed` outperforms `old` on `dev_pubchem_only` by **`+0.0020`** (`noref +0.0179 -> +0.0199`, `nolib +0.0188 -> +0.0208`, `twins +0.0116 -> +0.0129`) and on `timsbench` by **`+0.0294`** (`noref -0.0687 -> -0.0393`, `nolib -0.0687 -> -0.0392`, `twins -0.0294 -> +0.0000`).

## 3. `boardsim_ac` Evaluation (`dev_2_3` Sweep & Single Locked `sealed_1_3` Read)

Records: [weight_curve_dev04_and_dev23.json](weight_curve_dev04_and_dev23.json), [boardsim_sealed_1_3_locked.json](boardsim_sealed_1_3_locked.json) (`20 x 400` virtual boards, congener-cluster 95% CIs, `max_abs_std_ratio_err = 0.0`).

| Split | Weight | Comparison | Overall Delta (`95% CI`) | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `Class3A_1hop` | `Class3B_cluster` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `dev_2_3` | `0.015` | `T07 vs w=0` | `+0.00029 [-0.00012, +0.00084]` | `+0.00007` | `+0.00040` | `+0.00090` | `+0.00001` | `+0.00004` |
| `dev_2_3` | `0.015` | `T07 vs old` | `+0.00003 [-0.00006, +0.00016]` | `+0.00000` | `+0.00021` | `-0.00009` | `+0.00000` | `+0.00000` |
| **`dev_2_3`** | **`0.020`** | **`T07 vs w=0`** | **`+0.00036 [-0.00005, +0.00094]`** | **`+0.00007`** | **`+0.00039`** | **`+0.00119`** | **`+0.00006`** | **`+0.00006`** |
| **`dev_2_3`** | **`0.020`** | **`T07 vs old`** | **`+0.00012 [-0.00002, +0.00032]`** | **`+0.00000`** | **`+0.00040`** | **`+0.00015`** | **`+0.00000`** | **`+0.00000`** |
| `dev_2_3` | `0.050` | `T07 vs w=0` | `-0.00027 [-0.00171, +0.00075]` | `+0.00009` | `-0.00245` | `+0.00131` | `-0.00015` | `+0.00018` |
| `dev_2_3` | `0.050` | `T07 vs old` | `-0.00009 [-0.00036, +0.00033]` | `+0.00004` | `+0.00038` | `-0.00084` | `-0.00008` | `+0.00003` |
| `dev_2_3` | `0.100` | `T07 vs w=0` | `-0.00053 [-0.00267, +0.00088]` | `+0.00011` | `-0.00547` | `+0.00331` | `-0.00026` | `+0.00033` |
| `dev_2_3` | `0.100` | `T07 vs old` | `-0.00020 [-0.00161, +0.00095]` | `-0.00187` | `+0.00063` | `+0.00023` | `-0.00008` | `+0.00003` |
| `dev_2_3` | `0.150` | `T07 vs w=0` | `+0.00025 [-0.00312, +0.00408]` | `+0.00336` | `-0.00706` | `+0.00563` | `-0.00032` | `+0.00049` |
| `dev_2_3` | `0.150` | `T07 vs old` | `-0.00029 [-0.00193, +0.00130]` | `-0.00185` | `-0.00140` | `+0.00194` | `-0.00016` | `+0.00025` |
| `dev_2_3` | `0.250` | `T07 vs w=0` | `+0.00182 [-0.00203, +0.00617]` | `+0.00358` | `-0.00384` | `+0.00868` | `+0.00067` | `+0.00037` |
| `dev_2_3` | `0.250` | `T07 vs old` | `+0.00003 [-0.00172, +0.00207]` | `-0.00183` | `+0.00044` | **`+0.00131`** | `-0.00001` | `+0.00024` |
| **`sealed_1_3`** *(single locked)* | **`0.020`** | **`T07 vs w=0`** | **`+0.00029 [-0.00024, +0.00088]`** | **`+0.00003`** | **`+0.00002`** | **`+0.00156`** | `-0.00011` | `-0.00007` |
| **`sealed_1_3`** *(single locked)* | **`0.020`** | **`T07 vs old`** | **`+0.00003 [-0.00007, +0.00019]`** | **`+0.00000`** | **`+0.00000`** | **`+0.00031`** | `-0.00005` | `-0.00013` |

## 4. Board Forecast & Integration Notes for `T33`
- **Board forecast:** `+0.000` from `enveda_0_4` (`+0.0000`) and `timsbench` (`+0.0000` vs `w=0`, `+0.0098` vs old `w=0.020`), and `+0.0003` (`+0.0016` on `Class2B_unannot`) from `boardsim_ac` `sealed_1_3` — well within the `0.03` single-board noise band, while strictly eliminating the `timsbench` missing-adduct failure mode and restoring valid per-candidate subformula tokenization on the `72.7%` of multi-formula shortlists.
- **Integration notes for `T33`:** Wire `per_candidate_formula=True` and `infer_missing_adduct=True` into `pipeline/config.py` / `isomer_rank/stage.py` (`apply_stage_subformula_ranker`) alongside `T08`'s conditional weighting (`w_base=0.020`, `w_pub=0.250`), where T07's fixes add an additional `+0.0020` on `dev_pubchem_only` (`+0.0013` on `boardsim_ac` `Class2B_unannot`) and `+0.0294` on `timsbench`.
