# Wave 13 W13-A1 — Zero-Prior Pure-Neural Library Veto & Soft Rank-2 Demotion (Track 1A — Path C1)

**Verdict:** **DROP** — both **Soft Rank-2 Demotion** and **Hard Veto** on marginal `[eff_cut, 0.85)` library promotions using strictly zero-prior 4-channel pure-neural `combiner_v2` agreement fail the keep gate on `dev04` across `wave_d_s4_t1a`, `wave_d_s4_t1a_v2`, `wave_d_s4_t1a_v2_t1c`, and `wave_d_s4_t1a_v2_t1c + metasci_clean.parquet`. Production files (`pipeline/isomer_rank/library_match.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/config.py`) remain 100% untouched.
**Compute:** `0` GPU CUs (CPU only, `OMP_NUM_THREADS=1`, `nice -n 10`). **CASMI reads:** `0`.

---

## Pre-Registered Prediction vs Observed Outcome

- **Pre-registered prediction:** `+0.0040` `np_0_4 noref`, `+0.0080` `enveda_0_4 noref`, `-0.0008` `np_0_4 has_ref_twins`; board forecast `+0.002` to `+0.004`.
- **Keep gate:** Paired bootstrap 95% CI strictly `> 0` on `np_0_4 noref` AND `enveda_0_4 noref` (or `enveda_light_le348`), AND strict `twins` safety: `np_0_4 has_ref_twins >= -0.0015`, `enveda_0_4 twins >= -0.0015`, and `gnps_0_4` `PubOnly` (`gnps_pubchem_only`) `twins >= -0.0020`.
- **Observed strict 5-fold OOF on `wave_d_s4_t1a_v2_t1c + metasci_clean.parquet`:**
  - `soft_rank2_rank`: `np_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `enveda_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `enveda_0_4 twins = -0.0030 [-0.0089, +0.0000]` (4/5 folds select `baseline`).
  - `soft_rank2_zgap`: `np_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `enveda_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `gnps_pubchem_only twins = -0.0010 [-0.0030, +0.0000]`.
  - `hard_veto_rank`: `np_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `enveda_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `enveda_0_4 twins = -0.0030 [-0.0089, +0.0000]` (4/5 folds select `baseline`).
  - `hard_veto_zgap`: `np_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `enveda_0_4 noref = +0.0000 [+0.0000, +0.0000]`, `gnps_pubchem_only twins = -0.0017 [-0.0050, +0.0000]`.
- **Outcome:** Decisive **DROP** (zero OOF `noref` gain on the current order stack, and every fixed rank threshold that gains `>= +0.001` on `np_0_4 noref` fails `enveda_0_4 twins` and/or `gnps_pubchem_only twins`, while `enveda_0_4 noref` 95% CI includes `0` everywhere).

---

## 1. Root-Cause Diagnostic: Why Marginal `[eff_cut, 0.85)` Pure-Neural Veto Has No Headroom Post-`t1a_v2`

On `wave_d_s4_t1a_v2_t1c + metasci_clean.parquet` (`noref` vs `nolib`), the residual `wrong_library_promotion` loss breaks down as follows:

| Dataset | Hurt mols (`noref < nolib`) | Total MRR loss | `max_lib >= 0.85` (untouched) | All promos `< 0.85` | Top promo `pure_rank > 10` | Top promo `pure_rank > 15` | Top promo `pure_zgap < -2.0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` (`171`) | `11` | `-0.0249` | `4` (`36.4%`) | `7` | `2` | `2` | `0` |
| `public_natural_products` (`867`) | `71` | `-0.0367` | `43` (`60.6%`) | `28` | `10` | `5` | `2` |

Marginal `[eff_cut, 0.85)` promotion distributions in pure-neural `combiner_v2` (strictly 4-channel `ranker + glacier(+iceberg) + flare_v1 + flare_v2`, zero prior/frag/loss/analogue):

| Dataset | `noref` marginal false promos (in-SL / out-SL) | `noref` median `pure_rank` | `noref` `rank > 10` / `z < -2.0` | `twins` marginal true promos (in-SL / out-SL) | `twins` median `pure_rank` | `twins` `rank > 10` / `z < -2.0` |
|---|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` | `29` (`28 / 1`) | `5.5` | `7 / 0` | `38` (`38 / 0`) | `2.0` | `1 / 0` |
| `timsbench_plant_standards` | `1` (`1 / 0`) | `5.0` | `0 / 0` | `3` (`3 / 0`) | `5.0` | `1 / 0` |
| `public_natural_products` | `85` (`83 / 2`) | `4.0` | `24 / 5` | `104` (`103 / 1`) | `2.0` | `5 / 1` |
| `gnps_timstof_stress` | `228` (`222 / 6`) | `3.0` | `21 / 14` | `319` (`318 / 1`) | `1.0` | `9 / 1` |

Two structural causes explain the collapse:
1. **`t1a_v2` already pruned the low-agreement false promotions:** Adding `light_cutoff=0.80 <= 350 Da` + `min_linear_cosine=0.50` + `polarity_blend=0.75` + `min_matched=4` removed the noisy false matches that pure neural ranked poorly. The surviving marginal `[eff_cut, 0.85)` false promotions are close structural isomers with median pure-neural rank `3.0–5.5` (`0` Enveda hurt molecules have `pure_zgap < -2.0`, and only `2` have `pure_rank > 10`).
2. **Tight `twins` safety vs tiny `noref` ceiling:** Even a single demoted true marginal twin on `enveda_0_4` (`-0.0030` RR) or `timsbench` (`-0.0294` RR) or `2–4` true marginal twins on `gnps_pubchem_only` (`-0.0020` to `-0.0037`) violates the `twins` safety floors (`enveda_0_4 twins >= -0.0015`, `gnps_pubchem_only twins >= -0.0020`). On `enveda_0_4 noref`, `soft_rank2` scores exact `+0.0000` across every threshold `R in {8..25}` and `Z in {1.5..3.0}` because the `2` affected molecules do not have the true answer at Rank 1 unpromoted.

---

## 2. Full Fixed-Grid & Strict 5-Fold OOF Results (`wave_d_s4_t1a_v2_t1c + metasci_clean.parquet`)

All numbers are paired MRR@25 differences vs `wave_d_s4_t1a_v2_t1c + metasci_clean.parquet` (10,000-rep bootstrap 95% CIs; `nolib` is exact `+0.0000` everywhere). Full JSON in [w13a1_oof_results.json](w13a1_oof_results.json).

### Fixed Grid (`only_if_in_shortlist = True`, strictly zero-prior)

| Variant | `np_0_4 noref` | `enveda_0_4 noref` | `enveda_l348 noref` | `np_0_4 has_ref_twins` | `enveda_0_4 twins` | `gnps_pubchem_only twins` |
|---|---|---|---|---|---|---|
| `sr2_R8` | `+0.0029 [+0.001, +0.005]` | `+0.0000 [+0.000, +0.000]` | `+0.0000` | `-0.0011 [-0.005, +0.003]` | **`-0.0030 [-0.009, +0.000]`** | **`-0.0030 [-0.008, +0.001]`** |
| `sr2_R10` | `+0.0024 [+0.000, +0.005]` | `+0.0000 [+0.000, +0.000]` | `+0.0000` | `+0.0002 [-0.003, +0.004]` | **`-0.0020 [-0.009, +0.003]`** | `-0.0020 [-0.006, +0.002]` |
| `sr2_R15` | `+0.0010 [+0.000, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000` | `-0.0005 [-0.002, +0.001]` | **`-0.0030 [-0.009, +0.000]`** | `-0.0020 [-0.005, +0.000]` |
| `sr2_R25` | `+0.0010 [+0.000, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000` | `-0.0005 [-0.002, +0.001]` | **`-0.0030 [-0.009, +0.000]`** | `+0.0000 [+0.000, +0.000]` |
| `sr2_Z2.0` | `+0.0010 [+0.000, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000` | `+0.0000 [-0.002, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000 [+0.000, +0.000]` |
| `hv_R8` | `+0.0045 [+0.002, +0.007]` | `+0.0025 [+0.000, +0.006]` | `+0.0000` | **`-0.0023 [-0.007, +0.002]`** | **`-0.0030 [-0.009, +0.000]`** | **`-0.0034 [-0.010, +0.002]`** |
| `hv_R10` | `+0.0037 [+0.002, +0.006]` | `+0.0015 [+0.000, +0.004]` | `+0.0000` | `-0.0004 [-0.005, +0.004]` | **`-0.0020 [-0.009, +0.003]`** | **`-0.0037 [-0.010, +0.001]`** |
| `hv_R15` | `+0.0019 [+0.001, +0.004]` | `+0.0015 [+0.000, +0.004]` | `+0.0000` | `-0.0005 [-0.003, +0.002]` | **`-0.0030 [-0.009, +0.000]`** | **`-0.0036 [-0.009, +0.000]`** |
| `hv_Z2.0` | `+0.0010 [+0.000, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000` | `-0.0004 [-0.003, +0.002]` | `+0.0000 [+0.000, +0.000]` | `+0.0000 [+0.000, +0.000]` |

### Strict 5-Fold Nested OOF Across All 4 Stacks

| Stack | OOF Family | Fold Selections (`0..4`) | `np_0_4 noref` | `enveda_0_4 noref` | `np_0_4 has_ref_twins` | `enveda_0_4 twins` | `gnps_pubchem_only twins` |
|---|---|---|---|---|---|---|---|
| `wave_d_s4_t1a` | `soft_rank2_zgap` | `Z2.0, Z2.0, Z2.0, Z1.5, Z2.0` | `+0.0029 [+0.0010, +0.0053]` | `+0.0030 [+0.0000, +0.0089]` | `+0.0005 [-0.0011, +0.0027]` | `+0.0000` | `-0.0020` |
| `wave_d_s4_t1a` | `hard_veto_zgap` | `Z2.0, Z2.0, Z2.0, Z1.5, Z2.0` | `+0.0033 [+0.0012, +0.0059]` | `+0.0030 [+0.0000, +0.0090]` | `+0.0003 [-0.0023, +0.0026]` | `+0.0000` | `-0.0017` |
| `wave_d_s4_t1a` | `soft_rank2_rank` / `hard_veto_rank` | `baseline` x 5 | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `wave_d_s4_t1a_v2` | `soft_rank2_all` | `Z1.5, R25, base, Z1.5, Z1.5` | **`+0.0000 [+0.0000, +0.0000]`** | **`+0.0000`** | `-0.0005` | `-0.0030` | `-0.0010` |
| `wave_d_s4_t1a_v2_t1c` | `soft_rank2_all` | `Z1.5, R25, base, Z1.5, Z1.5` | **`+0.0000 [+0.0000, +0.0000]`** | **`+0.0000`** | `-0.0005` | `-0.0030` | `-0.0010` |
| `wave_d_s4_t1a_v2_t1c_metasci` | `soft_rank2_all` | `Z1.5, R25, base, Z1.5, Z1.5` | **`+0.0000 [+0.0000, +0.0000]`** | **`+0.0000`** | `-0.0005` | `-0.0030` | `-0.0010` |
| `wave_d_s4_t1a_v2_t1c_metasci` | `hard_veto_all` | `Z2.0, R25, base, Z1.5, Z2.0` | **`+0.0000 [+0.0000, +0.0000]`** | **`+0.0000`** | `-0.0005` | `-0.0030` | `-0.0017` |

---

## 3. Mandatory Shuffled-Neural Control & Non-Shortlist Ablation

- **Shuffled-Neural Control (`wave_d_s4_t1a_v2_t1c_metasci`, within-molecule shortlist permutation, seed `20261204`):**
  - `sr2_R10_shuffled`: `np_0_4 noref = +0.0136`, `np_0_4 has_ref_twins = -0.0539`, `enveda_0_4 twins = -0.0982`, `gnps_pubchem_only twins = -0.1030` (vs real `sr2_R10`: `np_0_4 has_ref_twins = +0.0002`, `enveda_0_4 twins = -0.0020`, `gnps_pubchem_only twins = -0.0020`).
  - `hv_R10_shuffled`: `np_0_4 noref = +0.0136`, `np_0_4 has_ref_twins = -0.0132`, `enveda_0_4 twins = -0.0208`, `gnps_pubchem_only twins = -0.0213`.
  - **Interpretation:** Pure-neural ranking genuinely separates true vs false marginal promotions (`> 20x` lower `twins` damage than random thinning), confirming the neural signal is real — but the residual headroom on `t1a_v2_t1c` is simply too small (`2` Enveda molecules, `10` Public NP molecules) to clear the strict `twins` guard and `95% CI > 0` keep gate.
- **Non-shortlist ablation (`only_if_in_shortlist = False`):** Treating out-of-shortlist marginal promotions (`pure_neural = NaN`) as failing lifts `sr2_Z2.0` OOF `np_0_4 noref` to `+0.0015 [+0.0000, +0.0034]` (`enveda_0_4 noref +0.0030 [+0.0000, +0.0089]`, both CIs include `0`), solely via 1 Enveda molecule, while degrading `gnps_pubchem_only twins` (`-0.0020` to `-0.0057`) and indirectly leaking `npflag`/`npobt` shortlist selection (violating `library-score-gate-17nov`).

---

## 4. Official `judge.py cube --tier dev04` Records

Official records against frozen `wave_d_s4_t1a` baseline:
- [judge_cube_dev04_hv_r10_t1a.json](judge_cube_dev04_hv_r10_t1a.json): `hv_R10` on `wave_d_s4_t1a` — `np_0_4 noref +0.0091 [+0.0057, +0.0130]`, `enveda_0_4 noref +0.0094 [+0.0020, +0.0194]`, **but** `twins` regresses: `enveda_0_4 -0.0026`, `timsbench -0.0294`, `gnps_0_4 -0.0022 [-0.0044, -0.0003]`, `dev_pubchem_only -0.0069 [-0.0150, +0.0000]`.
- [judge_cube_dev04_hv_z20_t1a.json](judge_cube_dev04_hv_z20_t1a.json): `hv_Z2.0` on `wave_d_s4_t1a` — `np_0_4 noref +0.0031 [+0.0011, +0.0056]`, `enveda_0_4 noref +0.0030 [+0.0000, +0.0090]` (CI includes `0`), `twins` neutral (`enveda_0_4 +0.0000`, `dev_pubchem_only +0.0000`).
- [judge_cube_dev04_hv_r10_t1a_v2_t1c.json](judge_cube_dev04_hv_r10_t1a_v2_t1c.json): `hv_R10` on `wave_d_s4_t1a_v2_t1c` vs `wave_d_s4_t1a` — `timsbench twins -0.0294`, `dev_pubchem_only twins -0.0126 [-0.0230, -0.0035]`.
- [judge_cube_dev04_hv_z20_t1a_v2_t1c.json](judge_cube_dev04_hv_z20_t1a_v2_t1c.json): `hv_Z2.0` on `wave_d_s4_t1a_v2_t1c` vs `wave_d_s4_t1a` — `np_0_4 noref +0.0169`, `enveda_0_4 noref +0.0237` (incremental `+0.0000` on Enveda and `+0.0010` on NP over `t1a_v2_t1c`).

---

## Proposed `graveyard.jsonl` Entry (for integrator)

```json
{"id": "w13a1-pure-neural-lib-veto-04dec", "date": "2026-12-04", "track": "track1", "idea": "W13-A1", "verdict": "DROP", "reason": "Zero-prior 4-channel pure-neural combiner_v2 veto (Hard Veto and Soft Rank-2 Demotion on marginal [eff_cut, 0.85) promotions, R in {8,10,15,20,25} and z-gap M in {1.5,2.0,2.5,3.0}) collapses to +0.0000 [+0.0000,+0.0000] strict 5-fold OOF on np_0_4 noref and enveda_0_4 noref across wave_d_s4_t1a_v2, wave_d_s4_t1a_v2_t1c, and wave_d_s4_t1a_v2_t1c+metasci. Post-t1a_v2, only 11 Enveda mols are hurt by wrong_library_promotion (4 have max_lib>=0.85, 7 marginal, only 2 with top promo pure_rank>10 and 0 with pure_zgap<-2.0; median false marginal pure_rank=3.0-5.5), while any rank threshold gaining >=+0.001 np_0_4 noref violates twins safety (enveda_0_4 twins -0.0020 to -0.0030, timsbench -0.0294, gnps_pubchem_only twins -0.0020 to -0.0037). Shuffled-neural control confirms pure-neural signal is real (20x less twins harm than random thinning), but post-t1a_v2 marginal headroom is exhausted.", "record": "pipeline/results/track1a_w13_neural_veto/README.md"}
```
