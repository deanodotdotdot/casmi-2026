# Wave 14-2 Task Card T14 (`E03`): Synthetic Reference-Free Shift Verifier for `#59` Parents & `ΔF=0` Seed Edits

- **Verdict:** **`DROP`** (0 CU, 0 CASMI reads, 0 `sealed_1_3` reads; Kill Rule triggered cleanly: 5-fold OOF AP gain on `#59` + `ΔF=0` pairs `< +0.015`).
- **Branch:** `exp-w14-t14-p59-seed-shift` (branched from `main` `98230193`)
- **Track:** `track2`
- **Code & Tests:**
  - [parent_shift.py](file:///home/dean/mass-spec-exp-w14-t14-p59-seed-shift/pipeline/isomer_rank/parent_shift.py) (opt-in `enable_synthetic_parent_shift: bool = False`, default 100% bit-exact)
  - [test_w14_t14_p59_seed_shift.py](file:///home/dean/mass-spec-exp-w14-t14-p59-seed-shift/pipeline/tests/test_w14_t14_p59_seed_shift.py)
  - [run_kill_test.py](file:///home/dean/mass-spec-exp-w14-t14-p59-seed-shift/pipeline/results/w14_t14_p59_seed_shift/run_kill_test.py)
  - [kill_test_report.json](file:///home/dean/mass-spec-exp-w14-t14-p59-seed-shift/pipeline/results/w14_t14_p59_seed_shift/kill_test_report.json)

## Hypothesis

Replacing `parent_shift.py`'s all-zero fallback on unmeasured `#59` COCONUT parents (`p_ref_idx < 0`) with reference-free conserved-core vs modification-site simulated peak concordance (`syn_core_cos`, `syn_site_gain_cos`, `syn_harmonic_core_site`, `syn_simile_sim_parent`) and on `ΔF=0` seed isomers (`regio_swap`, `mmp_seed`, `glyco_core`) with signed unique-peak concordance against top-1 known seed `S_0` (`syn_seed_diff_adv`) lifts strict 5-fold OOF Average Precision (AP) by `>= +0.015` on `#59` + `ΔF=0` pairs.

## Outcome & Evidence (`kill_test_report.json`)

Evaluated strictly on `dev04` folds `0..4` natural products (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `noref` `novB`, `#51a`-filtered `live` pool, strictly excluding `fold == -1` / `external_check` molecules: `N = 24,943` candidates / `679` true hits across `1,028` molecules, `top_k_sim = 6`, `11,611` cached e35 GLACIER v2 spectra, all monotone `+1` logistic/HGBR constraints verified `True`, `0` CASMI reads, `0` `sealed_1_3` reads).

Two evaluation views were tested in strict 5-fold OOF:
1. **Masked-reference (`#59`-equivalent proxy) view (`v1_syn_masked`):** masks out all measured parent MS2 spectra (`p_ref_idx < 0`) so parent-edit pairs use ONLY cached `sim_p` + `sim_c` (`syn_core_cos`, `syn_site_gain_cos`, `syn_harmonic_core_site`, `syn_simile_sim_parent`, firing on `1,162` rows), while `ΔF=0` seed isomers use `syn_seed_diff_adv` against top-1 known seed `S_0` (firing on `4,868` rows). Because live-pool synthetic parent features fire on only `57` rows (`3` Enveda + `54` Public NP, `0` TIMS Bench), the `#59` unmeasured-parent verdict rests on this masked-reference proxy view.
2. **Real live-pool view (`v1_shift_syn` vs `v1_shift`):** measured parents keep `#36` `dd_*` (`1,089` rows), unmeasured parents use `syn_parent` (`57` rows), and `ΔF=0` seed isomers use `syn_seed_diff_adv` (`4,868` rows).

| Subset (`dev04` folds 0–4 NP `noref` `novB`) | `N` | Hits | `AP(v1)` | `AP(v1_shift)` | `AP(v1_shift_syn)` | `AP(v1_syn_masked)` | `Δ(syn_masked vs v1)` | `Δ(sh_syn vs sh)` | `Δ(ens50_sh_syn vs base)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`top6_combined_p59sim_plus_df0`** | 6,142 | 534 | `0.817898` | `0.823101` | `0.823362` | `0.824647` | **`+0.006749`** | `+0.000261` | `+0.000205` |
| **`top6_p59sim_unmeasured_parent`** | 1,200 | 330 | `0.890553` | `0.901940` | `0.901870` | `0.902621` | **`+0.012069`** | `-0.000070` | `+0.000294` |
| **`top6_df0_seed_isomers`** | 4,942 | 204 | `0.678191` | `0.676465` | `0.676100` | `0.678921` | **`+0.000730`** | `-0.000365` | `+0.000342` |
| `all_np` | 24,943 | 679 | `0.726648` | `0.731997` | `0.732156` | `0.732571` | `+0.005923` | `+0.000158` | `+0.000143` |
| `all_p59sim_unmeasured_parent` | 10,062 | 436 | `0.787167` | `0.795961` | `0.795785` | `0.796081` | `+0.008914` | `-0.000177` | `+0.000096` |
| `all_df0_seed_isomers` | 14,881 | 243 | `0.609596` | `0.611019` | `0.611013` | `0.612073` | `+0.002477` | `-0.000006` | `+0.000443` |

### Univariate Feature Diagnostics (`top6`, finite-pair Pearson `r`)

| Feature | Subset | Nonzero | Mean Hit | Mean Decoy | AUC | AP | `r(glacier_v2)` | `r(sp_plus_f)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `syn_core_cos` | `par_top6` | `0.9350` | `0.39705` | `0.34428` | `0.56005` | `0.33778` | `0.5162` | `0.5227` |
| `syn_site_gain_cos` | `par_top6` | `0.9317` | `0.37123` | `0.28872` | `0.60590` | `0.35061` | `0.4501` | `0.4905` |
| `syn_harmonic_core_site` | `par_top6` | `0.9000` | `0.30687` | `0.23206` | `0.60094` | `0.37134` | `0.4338` | `0.4901` |
| `syn_simile_sim_parent` | `par_top6` | `0.9642` | `0.58692` | `0.53459` | `0.55813` | `0.33853` | `0.6170` | `0.6377` |
| `syn_seed_diff_adv` | `df0_top6` | `0.9694` | `0.06595` | `-0.00861` | `0.60603` | `0.05950` | `0.1383` | `0.0858` |
| `syn_composite` | `comb_top6` | `0.9684` | `0.28197` | `0.04701` | `0.74692` | `0.22864` | `0.2519` | `0.2222` |
| `syn_composite_vs_pool_max` | `par_top6` | `0.5592` | `-0.02330` | `-0.04110` | `0.66356` | `0.39769` | `0.1181` | `0.0797` |
| `syn_composite_vs_pool_second` | `par_top6` | `0.9775` | `0.12080` | `-0.01087` | `0.71521` | `0.55411` | `0.2125` | `0.1840` |

## Why It Failed the Kill Gate

1. **`ΔF=0` seed isomers (`regio_swap`, `mmp_seed`, `glyco_core`) gain essentially zero OOF AP (`+0.000730` vs `v1`, `-0.000365` vs `v1_shift`):** Although `syn_seed_diff_adv` has modest univariate separation (`mean_hit = +0.06595` vs `mean_decoy = -0.00861`, `AUC = 0.60603`) and low linear correlation with `glacier_v2` (`r = 0.1383`, `n = 4,860`) and `sp_plus_f` (`r = 0.0858`), its standalone precision is very weak (`AP = 0.05950` on a `4.1%` base rate) and it adds negligible discrimination on top of the 42-feature `v1` / 50-feature `v1_shift` specialists.
2. **Unmeasured `#59` parents (masked-reference proxy view) recover the `#36` shift lift (`+0.012069` vs `v1`, matching the measured-parent oracle `+0.011387`), but stay below the `+0.015` kill gate:** The four synthetic parent features are moderately correlated with `glacier_v2` (`r = 0.4338–0.6170`, `n = 1,186`) and `sp_plus_f` (`r = 0.4901–0.6377`). Even on the pure masked-parent subset (`N = 1,200`, `330` hits), 5-fold OOF AP lift is `+0.012069` (`+0.007090` in the `50/50` ensemble), which dilutes to `+0.006749` across combined `#59`-proxy + `ΔF=0` pairs (`+0.000261` noise on real live pools vs shipped `v1_shift`).
3. Per the Kill Rule (`< +0.015` OOF AP), full `judge.py lao` and `boardsim_ac` (`dev_2_3` / `sealed_1_3`) runs were skipped cleanly.

## Proposed `pipeline/docs/graveyard.jsonl` Line (for Integrator)

```json
{"id": "w14-t14-p59-seed-shift-05dec", "date": "2026-12-05", "track": "track2", "idea": "T14 / E03: Reference-free synthetic parent-shift features (conserved-core vs modification-site peak concordance + SIMILE on cached sim_p) for unmeasured #59 COCONUT parents and signed unique-peak concordance (syn_seed_diff_adv vs top-1 known seed S_0) for deltaF=0 seed isomers", "verdict": "DROP", "evidence": "0-CU strict 5-fold OOF kill-test on dev04 folds 0-4 NP noref novB (1,028 mols, N=24,943, 679 hits, top_k_sim=6, 11,611 cached GLACIER v2 sims, monotone +1 verified, 0 CASMI / 0 sealed_1_3 reads; live synthetic parent fired on 57 rows so #59 verdict rests on masked-reference proxy): combined #59-proxy + dF=0 top6 (N=6,142, 534 hits) AP 0.817898 -> 0.824647 (+0.006749 < +0.015 kill gate); real live-pool v1_shift -> v1_shift_syn +0.000261 (ens50 +0.000205); dF=0 seed isomers top6 (N=4,942, 204 hits) +0.000730 vs v1 / -0.000365 vs v1_shift (univariate syn_seed_diff_adv AUC 0.60603, AP 0.05950, r_glacier_v2=0.1383); pure #59-proxy unmeasured-parent top6 (N=1,200, 330 hits) +0.012069 vs v1 (matching measured-parent oracle +0.011387, still < +0.015, r_glacier_v2=0.4338-0.6170).", "why_failed": "On dF=0 seed isomers, peak-level subtraction (sim_c - sim_S0) has low standalone AP (0.05950 on a 4.1% hit rate) and adds negligible lift (+0.000730 vs v1, -0.000365 vs v1_shift) on top of the shipped 42/50-feature specialists; on unmeasured #59 parents, reference-free core-vs-site-gain concordance (r=0.43-0.62 with glacier_v2) recovers the ~+0.012 measured-parent shift lift but stays below the +0.015 kill threshold and adds only +0.000261 noise when stacked on v1_shift on live dev04 pools.", "rule": "Do not add reference-free synthetic seed-diff features (sim_c - sim_S0) to the Track 2 specialist for dF=0 seed isomers, and do not expand v1_shift with synthetic parent-shift columns on live pools; only revisit reference-free core-vs-site-gain shift if a dedicated #59-only unmeasured-parent specialist is needed.", "ref": "pipeline/results/w14_t14_p59_seed_shift/README.md"}
```
