# Wave 14-1 Task Card T11 — Spectrum-Only Adduct-Regime Routing for W13-C1 (`#73` + `E10-Step2`)

## Verdict: **DROP**

- **Compute spent:** `0.0 CU` (local CPU only).
- **CASMI / external-check reads:** `0` (`casmi_files_read = 0`, folds `0..4` only).
- **Variance lock:** exact `0%` prior shrinkage (`stdR == 1.000000`, `max_abs_std_ratio_err == 0.0` across all `dev04_cube` and `boardsim_ac` runs).
- **Production z-score parity (T05 fix):** all W13-C1 z-scores computed strictly from raw `h2` and `h1_bce` within each molecule's shortlist (`scv2.zscore_shortlist_1d`, bit-identical to `pipeline/subformula_ranker/scorer.py:97-108, 473-474`).

## Hypothesis

In Wave 14-0 (`T04 M4`), standalone `W13-C1` (`75/25 H1+H2`) scored `0.17673` MRR@25 vs `ICEBERG` backfill `0.10519` (`+0.07153`, `16W/7L/15T`) on the `38` no-`GLACIER` `dev04` molecules (`37` `pos_na_k` + `1` `neg_mh`; `16` `public_natural_products` + `22` `gnps_timstof_stress`). We tested whether giving `W13-C1` a dedicated spectrum-only weight in the `missing_glacier` backfill slot (focused `#73`) or L2-shrunk 5-regime + `missing_glacier` weights and `h1_frac_regime` (`E10-Step2`) lifts alkali natural-product reranking with exact `0%` prior shrinkage.

## Outcome & Why It Drops

1. **Focused `#73` no-GLACIER alkali slot fails the `+0.03` / CI-positive gate and is negative under strict 5-fold nested OOF:**
   - Inside the full `wave_d_s4_t1a_v2_t1c` pipeline, the 38 no-GLACIER molecules already score **`0.37125`** MRR@25 (no W13-C1) / **`0.37019`** (shipped uniform `w=0.015`, `h1_frac=0.25`) from `ranker_ens4 + FLARE v1 + FLARE v2 + ICEBERG backfill + fragment/loss/analogue + formula_llr + frozen DB priors`.
   - **Augmenting ICEBERG backfill (`augment_iceberg`)** on the primary nested-OOF grid `{0.10, 0.20, 0.30, 0.40, 0.50}` selects `chosen_w_by_fold = {'0': 0.2, '1': 0.1, '2': 0.3, '3': 0.3, '4': 0.3}` (mean `0.24`) and scores **`-0.00547`** (`95% CI [-0.02135, +0.00510]`, `6W/2L/30T`) vs shipped `w=0.015` on the 38 no-GLACIER molecules across all 3 modes (`nolib`/`noref`/`twins`), with `dev_0_4` at **`-0.00006`** (`95% CI [-0.00024, +0.00006]`). Even the optimistic in-sample fixed peak (`w_nak = 0.30`) reaches only `+0.00862` (`7W/2L`), far below the `+0.03` gate.
   - **Replacing ICEBERG backfill (`replace_iceberg`)** immediately loses **`-0.01819`** at `w=0.015` (proving ICEBERG backfill contributes real orthogonal signal to `ranker + FLARE + priors` despite its lower standalone MRR@25). Under strict 5-fold nested OOF (`chosen_w = {'0': 0.4, '1': 0.4, '2': 0.5, '3': 0.5, '4': 0.4}`, mean `0.44`), `replace_iceberg` scores **`-0.00714`** (`95% CI [-0.08837, +0.06686]`, `11W/7L/20T`) vs shipped `w=0.015`.
   - Varying `h1_frac_nak` in `{0.00, 0.25, 0.50}` also remains negative under strict 5-fold nested OOF (`-0.00367` at `h1=0.00`, `-0.00547` at `h1=0.25`, `-0.01009` at `h1=0.50` for `augment_iceberg`).
2. **Full L2-shrunk 5-regime + `missing_glacier` routing (`E10-Step2`) fails Enveda and TIMS Bench hard gates across all lambdas:**
   - Across `l2_lambda` in `{0.00, 0.05, 0.20}`, outer-OOF raises `pos_mh` weight to `0.10` (`h1_frac = 0.50`), lifting `dev_pubchem_only` (`+0.00871`) and `dev_0_4` (`+0.00182` to `+0.00204` `noref`), **but** drops **`enveda_0_4` by `-0.00965`** (`nolib`/`noref`, `-0.00344` `twins`), **`timsbench` by `-0.02941`** (`nolib`/`noref`), **`np_0_4` by `-0.00204` to `-0.00211`** (`noref`), and **`no_glacier_38` by `-0.00478` to `-0.02361`**.
3. **`boardsim_ac` confirms zero real board lift (`dev_2_3` noise, single locked `sealed_1_3` exact zero):**
   - On `dev_2_3` (`1,175` primary pool mols, `683` unique molecules evaluated across `20 x 400` boards, `81` `missing_glacier` evaluations), locked `missing_glacier: 0.25` (all other regimes `0.015`, `h1_frac = 0.25`) scores **`+0.00014`** (`95% CI [-0.00044, +0.00102]`) vs shipped `w=0.015` (`Class1_twins: -0.00018`, `Class2A_coconut: +0.00074`, `Class2B_unannot: +0.00003`, `Class3A/3B: +0.00000`).
   - On the **single locked `sealed_1_3` read** (`526` primary pool mols, `526` unique molecules evaluated across `20 x 400` boards, `80` `missing_glacier` evaluations), `missing_glacier: 0.25` scores exact **`+0.00000`** (`95% CI [+0.00000, +0.00000]`) vs shipped `w=0.015` across all 5 strata (`0.47809` vs `0.47809`).

## Exact Paired Numbers (Synced Verbatim to Committed JSONs)

### 1. Focused `#73` Nested OOF (`augment_iceberg`, `t11_oof_sweep.json`) vs Shipped `w=0.015` (`noref` / `nolib` / `twins` identical on 38-mol)

| Slice | N | Shipped `w=0.015` | T11 Nested OOF | Paired Diff | 95% CI | W/L/T |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `no_glacier_38` (`noref`) | 38 | 0.37019 | 0.36473 | **-0.00547** | `[-0.02135, +0.00510]` | 6/2/30 |
| `no_glacier_np_16` (`noref`) | 16 | 0.39903 | 0.40297 | +0.00394 | `[+0.00000, +0.00825]` | 3/0/13 |
| `no_glacier_gnps_22` (`noref`) | 22 | 0.34922 | 0.33691 | -0.01231 | `[-0.03989, +0.00519]` | 3/2/17 |
| `pos_na_k_37` (`noref`) | 37 | 0.38020 | 0.37458 | -0.00561 | `[-0.02223, +0.00515]` | 6/2/29 |
| `pos_na_k_np_15` (`noref`) | 15 | 0.42563 | 0.42984 | +0.00420 | `[+0.00000, +0.00880]` | 3/0/12 |
| `enveda_0_4` (`noref`) | 168 | 0.85904 | 0.85904 | +0.00000 | `[+0.00000, +0.00000]` | 0/0/168 |
| `timsbench` (`noref`) | 17 | 0.91176 | 0.91176 | +0.00000 | `[+0.00000, +0.00000]` | 0/0/17 |
| `np_0_4` (`noref`) | 1028 | 0.71904 | 0.71911 | +0.00006 | `[+0.00000, +0.00014]` | 3/0/1025 |
| `np_cho` (`noref`) | 717 | 0.64992 | 0.65001 | +0.00009 | `[+0.00000, +0.00020]` | 3/0/714 |
| `dev_pubchem_only` (`noref`) | 501 | 0.70609 | 0.70618 | +0.00008 | `[+0.00000, +0.00025]` | 1/0/500 |
| `dev_0_4` (`noref`) | 3358 | 0.65468 | 0.65462 | **-0.00006** | `[-0.00024, +0.00006]` | 6/2/3350 |

Against `wave_d_s4_t1a_v2_t1c` (no W13-C1), T11 Nested OOF scores `no_glacier_38 = -0.00652 [-0.02255, +0.00427]` (`nolib`/`noref`/`twins`), `enveda_0_4 = +0.00000`, `timsbench = +0.00000`, `np_0_4 = +0.00030 / +0.00028 / +0.00009`, `dev_0_4 = +0.00082 / +0.00058 / +0.00052` (all positive lift over no-W13-C1 comes from the already-shipped uniform `w=0.015` on non-`missing_glacier` regimes). Note: `judge_dev04_oof_vs_t1a.json` and `judge_dev04_w030_vs_t1a.json` report `KEEP` (`+0.0160` on `np_0_4 noref`) strictly because `judge.py` compares against the older `wave_d_s4_t1a` frozen baseline (prior to `t1a_v2 + t1c + shipped w13c1`), NOT because of T11's regime routing.

### 2. `boardsim_ac` Results (`boardsim_dev_2_3.json` & `boardsim_sealed_1_3_locked.json`)

| Split | Config (`missing_glacier` w) | vs Shipped `w=0.015` Overall | 95% CI | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `stdErr` |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `dev_2_3` | `w_nak = 0.25` | +0.00014 | `[-0.00044, +0.00102]` | -0.00018 | +0.00074 | +0.00003 | `0.0` |
| `dev_2_3` | `w_nak = 0.30` | +0.00012 | `[-0.00049, +0.00098]` | -0.00018 | +0.00066 | +0.00003 | `0.0` |
| `sealed_1_3` (locked, 1 read) | `w_nak = 0.25` | **+0.00000** | `[+0.00000, +0.00000]` | +0.00000 | +0.00000 | +0.00000 | `0.0` |

## Code & Artifacts

- `pipeline/isomer_rank/spectral_combiner_v2.py`: clean, opt-in, default-`None` bit-exact (`0.0` diff) spectrum-only W13-C1 regime routing (`detect_missing_glacier_molecules`, `zscore_shortlist_1d`, `validate_regime_subformula_weights`, `validate_regime_subformula_h1_frac`, `resolve_subformula_regime_params`, `apply_regime_subformula_blend`, and opt-in kwargs on `apply_combiner`). Because T11 is `DROP`, no production profile enables it; the integrator may either archive records-only (reverting `spectral_combiner_v2.py`) or retain the tested opt-in utility.
- `pipeline/tests/test_w14_t11_regime_nak_slot.py`: 7 unit tests verifying default-`None` bit-exactness, `stdR == 1.000000` across all regimes, `w >= 0` & `h1_frac in [0, 1]` guards, spectrum-only invariance, `scorer._zscore_1d` parity, config roundtrip, and `drop_iceberg_backfill_on_subformula`.
- Committed records: `t11_oof_sweep.json`, `judge_dev04_oof_vs_t1a.json`, `judge_dev04_w030_vs_t1a.json`, `boardsim_dev_2_3.json`, `boardsim_sealed_1_3_locked.json`, `run_t11_oof_sweep.py`, `t11_cube_hook.py`, `run_t11_boardsim.py`, `summary.json`.

## Proposed `pipeline/docs/graveyard.jsonl` Line (for Integrator)

```json
{"id": "w14-t11-regime-nak-slot-05dec", "date": "2026-12-05", "track": "track3", "idea": "#73 + E10-Step2 / T11: Spectrum-only W13-C1 adduct-regime routing (dedicated missing_glacier Na/K slot and L2-shrunk 5-regime weights/h1_frac with exact 0% prior shrinkage)", "verdict": "DROP", "evidence": "0-CU dev04_cube 5-fold nested OOF (t11_oof_sweep.json, 0 CASMI reads, exact stdR==1.000000, raw h2/h1_bce shortlist z-scoring): focused missing_glacier nested OOF (mean w=0.24) scores -0.00547 [-0.02135, +0.00510] vs shipped w=0.015 on the 38 no-GLACIER mols (dev_0_4 -0.00006); replacing ICEBERG backfill loses -0.01819 at w=0.015 and -0.00714 [-0.08837, +0.06686] nested OOF; full L2-shrunk 5-regime routing fails enveda_0_4 (-0.00965 noref) and timsbench (-0.02941 noref) across all lambdas (0.00/0.05/0.20). On boardsim_ac (20x400), locked w_nak=0.25 vs shipped scores +0.00014 [-0.00044, +0.00102] on dev_2_3 (81 mg evals) and exact +0.00000 [+0.00000, +0.00000] on the single locked sealed_1_3 read (80 mg evals).", "why_failed": "Within the full wave_d_s4_t1a_v2_t1c pipeline the 38 no-GLACIER molecules already score 0.37019 MRR@25 (vs 0.177 standalone W13-C1 and 0.105 standalone ICEBERG); ICEBERG backfill carries real orthogonal signal (-0.01819 when dropped), W13-C1 adds no nested-OOF lift under variance lock, and raising per-regime weights on pos_mh regresses enveda_0_4 and timsbench.", "rule": "Do not replace ICEBERG backfill or upweight W13-C1 via spectrum-only adduct-regime routing (missing_glacier or 5-regime L2); keep shipped uniform w=0.015 (or T08 mol_top1_pubchem conditional routing) with ICEBERG backfill intact.", "ref": "pipeline/results/w14_t11_regime_nak_slot/README.md"}
```
