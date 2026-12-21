# Track 2B: Same-Formula (`ΔF = 0`) Regioisomer Generator v2

**Verdict: `KEEP`** on official `pipeline/evaluation/judge.py lao` (`noref` & `twins`, `--tier dev04`, live apples-to-apples baseline) and **`INCONCLUSIVE` (no `DROP`, all guards pass)** on official `judge.py dirs` (Condition A).

- **Scope & Strict CASMI Lock:** Evaluated strictly on unseen dev folds `0–4` (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`; `N = 3,370`, `fold != "external_check"`). Zero reads of `CASMI 2022 transfer` or `CASMI 2017`. Zero Colab/Modal GPU allocated. Zero edits to existing pipeline files (`config.py`, `stage.py`, etc. untouched in Wave 1).
- **Files:**
  - `pipeline/formula_to_isomer/regio_gen.py` — 6-family ring-preserving exact-formula (`ΔF = 0`) regioisomer generator with LPT parallel batch generation and exact `competition_key` verification.
  - `pipeline/isomer_rank/regio_stage.py` — Version 2 standalone augmentation & zero-prior pure-spectral gated merge enforcing all Track 2 rules unconditionally.
  - `pipeline/tests/test_regio_gen.py` — Unit and invariant test suite covering all 6 edit families, bridged oxonium/anhydro-sugar safety, LPT parallelism, anchored `zscore_mean`/`combiner_v2`/`frag_v2` exact parity, and all v2 Track 2 zero-harm merge/validation guards.
  - `pipeline/results/track2b_regio_v2/run_dev04_lao.py` — Full `dev04` Stage-1 + live Stage-2 scoring harness.
  - `pipeline/results/track2b_regio_v2/eval_v2_policies.py` — Policy sweep and standard `ranked.parquet` / `molecules.parquet` emitter.
  - `pipeline/results/track2b_regio_v2/policy_sweep.json` — Full 384-policy sweep table.
  - `pipeline/results/track2b_regio_v2/judge_lao_noref_dev04.json` — Official `judge.py lao --tier dev04 --mode noref` record.
  - `pipeline/results/track2b_regio_v2/judge_lao_twins_dev04.json` — Official `judge.py lao --tier dev04 --mode twins` record.
  - `pipeline/results/track2b_regio_v2/judge_dirs_condA_dev04.json` — Official `judge.py dirs --tier dev04` Condition A record.

---

## 1. Version 2 Design (Fixing Prototype #1 Completely)

Prototype #1 (`regio-gen-crt1-d4-m25-30nov` in `pipeline/docs/graveyard.jsonl`) inherited `top1_prior - 4.0` (~13–17 on annotated natural products) with no slot cap (`mean_gen_in_top25 ≈ 11.5`), flooding over real low-prior PubChem-only answers (`H = -0.0242`, `Net@25% = -0.0152`).

Version 2 (`regio_stage.merge_molecule_candidates` & `validate_regio_options`) enforces all Track 2 dead-end rules unconditionally:
1. **Hard slot cap `1 <= kmax <= 2`:** At most 1–2 generated candidates admitted per molecule (invalid values raise `ValueError`).
2. **Protected places 1 and 2 (`protect_top_m >= 2`):** Known ranks 1 and 2 plus all library-promoted knowns (`promoted=True`) stay strictly ahead of generated candidates (`H_top1 == 0.0000` guaranteed).
3. **Zero database prior & zero `NP_Score`:** Generated rows receive `prior = 0.0`; `regio_delta_prior` and `regio_np_delta_weight` are forbidden.
4. **Pure zero-prior spectral gating + `spectral_insert` (zero route boost vs knowns!):**
   - Admission gate: raw pure spectral score `sp_plus_f >= ref_sp + gate_margin`, where `ref_sp = max(sp_known[:5])` (`gate_anchor="max_top5"`).
   - Within-generated ordering: `sp_plus_f + route_weight * (log1p(n_routes) - log(2))` is used **strictly to rank eligible generated candidates among themselves** when choosing top `kmax` — never for admission or insertion against known candidates.
   - Placement (`insert_mode="spectral_insert"`): walks unpromoted knowns at ranks >= 3 in original `wave_d_s4` order and inserts an admitted generated candidate ahead of known candidate `k` **only when raw `sp_plus_f > k_sp`** (known wins ties). This protects low-prior PubChem-only true answers that sit at ranks 3+ despite having high pure spectral scores.

Selected v2 policy (`M_gen = 15`, `K_seed = 5`):
```json
{
  "kmax": 1,
  "protect_top_m": 2,
  "gate_anchor": "max_top5",
  "gate_margin": 1.0,
  "insert_mode": "spectral_insert",
  "route_weight": 0.5
}
```
*(Zero-route-weight ablation `route_weight = 0.0` with the same gate also passes all gates: `np_annotated Net@25% = +0.0097`, `enveda_0_4 Net@25% = +0.0150`, `dev_pubchem_only Net@25% = +0.0042`, `H_np04 = -0.0005`, `H_top1 = 0.0000`, `mean_gen = 0.167`.)*

---

## 2. Live Stage-2 Parity Verification (`N = 3,370` dev04 molecules, `63,684` unique live-scored pairs)

- `wave_d_s4` Condition A vs frozen `dev04_cube` baseline: `max_rr_diff = 0.00e+00` (`noref` and `twins`).
- Live neural probes (`n = 10–50` across all 4 dev datasets):
  - `GLACIER v2`: `max_abs_diff = 0.004991` (`n = 40`)
  - `FLARE v1` (`legacy`): `max_abs_diff = 0.000001` (`n = 50`)
  - `FLARE v2` (`formate_equal`): `max_abs_diff = 0.000000` (`n = 50`)
  - `ICEBERG 2.1 timsTOF` backfill: `max_abs_diff = 0.000000` (`n = 10`)
- Known-anchored evidence on Condition A across all 4 datasets:
  - `frag_v2`: `max_abs_diff <= 6.66e-16`
  - `substructure ana`: `max_abs_diff <= 6.66e-16`
- Stage-1 Cond B retained `Hit@15` (`K_seed = 5`): `enveda_natural_products` `61.9%` (`104/168`), `timsbench_plant_standards` `52.9%` (`9/17`), `public_natural_products` `44.7%` (`377/844`), `gnps_timstof_stress` `24.2%` (`566/2,341`).

---

## 3. Official `judge.py` Results (`--tier dev04`, Live Apples-to-Apples Baseline)

### 3.1 `judge.py lao` (`noref` & `twins`) — Both **`KEEP`**

| Slice (`dev04`) | Mode | `N` | `H_mrr25` | `H_top1` | `G_mrr25` (`G_hit25`) | `mean_gen` | **`Net@25%` [95% CI]** | **`Net@35%` [95% CI]** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`np_annotated`** | `noref` | 1,028 | `-0.0005` | `0.0000` | `0.0410` (`12.7%`) | `0.093` | **`+0.0099 [+0.0083, +0.0117]`** | **`+0.0141 [+0.0118, +0.0165]`** |
| **`enveda_0_4`** | `noref` | 168 | **`0.0000`** | `0.0000` | `0.0622` (`19.1%`) | `0.065` | **`+0.0155 [+0.0107, +0.0203]`** | **`+0.0218 [+0.0150, +0.0285]`** |
| **`dev_pubchem_only`** | `noref` | 501 | `-0.0009` | `0.0000` | `0.0200` (`6.0%`) | `0.194` | **`+0.0043 [+0.0026, +0.0062]`** | **`+0.0064 [+0.0040, +0.0090]`** |
| `np_0_4` | `noref` | 1,029 | `-0.0005` | `0.0000` | `0.0410` (`12.6%`) | `0.093` | `+0.0099 [+0.0082, +0.0116]` | `+0.0140 [+0.0118, +0.0164]` |
| `dev_0_4` | `noref` | 3,370 | `-0.0011` | `0.0000` | `0.0268` (`8.1%`) | `0.167` | `+0.0059 [+0.0051, +0.0067]` | `+0.0087 [+0.0076, +0.0098]` |
| `np_light_le348` | `noref` | 506 | `-0.0004` | `0.0000` | `0.0532` (`16.2%`) | `0.053` | `+0.0130 [+0.0104, +0.0157]` | `+0.0184 [+0.0147, +0.0221]` |
| `np_heavy_gt348` | `noref` | 523 | `-0.0006` | `0.0000` | `0.0292` (`9.2%`) | `0.132` | `+0.0069 [+0.0049, +0.0090]` | `+0.0099 [+0.0072, +0.0127]` |
| **`np_annotated`** | `twins` | 1,028 | `-0.0004` | `0.0000` | `0.0410` (`12.7%`) | `0.093` | **`+0.0100 [+0.0084, +0.0118]`** | **`+0.0141 [+0.0119, +0.0166]`** |
| **`enveda_0_4`** | `twins` | 168 | **`0.0000`** | `0.0000` | `0.0622` (`19.1%`) | `0.065` | **`+0.0155 [+0.0107, +0.0203]`** | **`+0.0218 [+0.0150, +0.0285]`** |
| **`dev_pubchem_only`** | `twins` | 501 | `-0.0005` | `0.0000` | `0.0200` (`6.0%`) | `0.194` | **`+0.0046 [+0.0029, +0.0065]`** | **`+0.0067 [+0.0043, +0.0092]`** |

### 3.2 `judge.py dirs` (Condition A, Answer Present) — **`INCONCLUSIVE`** (All Guards Pass, Zero `DROP`)

- `np_0_4 noref`: `0.6666 -> 0.6662` (`-0.0005 [-0.0008, -0.0002]`, `+0/-12`, `T1 549->549`)
- `enveda_0_4 noref`: `0.7916 -> 0.7916` (`+0.0000 [+0.0000, +0.0000]`, `+0/-0`, `T1 114->114`)
- `timsbench noref`: `0.8382 -> 0.8382` (`+0.0000 [+0.0000, +0.0000]`, `+0/-0`, `T1 12->12`)
- `np_cho noref`: `0.5883 -> 0.5876` (`-0.0007 [-0.0012, -0.0002]`, `+0/-12`, `T1 309->309`)
- `np_chno noref`: `0.8499 -> 0.8499` (`+0.0000 [+0.0000, +0.0000]`, `+0/-0`, `T1 214->214`)
- `dev_pubchem_only noref`: `0.6976 -> 0.6967` (`-0.0009 [-0.0016, -0.0003]`, `+0/-17`, `T1 304->304`)
- `np_0_4 twins`: `0.7850 -> 0.7847` (`-0.0004 [-0.0007, -0.0001]`, `+0/-8`, `T1 725->725`)

---

## 4. Projected Kaggle `2× Tesla T4` Extra Runtime (400 Test Molecules, `M_gen = 15`)

Grounded in recorded `wave_d_s4` Kaggle `2× T4` timings (`59127707`, `~55 min` baseline for 400 molecules × 100 shortlisted knowns) and measured `regio_gen` Stage-1 timings:
- `regio_gen` Stage-1 (`K_seed = 5`, 4 CPUs): `+0.9 min`
- `ens4_AB_ema` pre-filter (`2× T4`): `+1.8 min`
- LPT `resolve_exact_keys` (`M_gen + 20 = 35` buffer, 4 CPUs): `+1.4 min`
- `GLACIER v2` (`M_gen = 15`, `2× T4`): `+3.7 min`
- `FLARE v1+v2` (`M_gen = 15`, `2× T4`): `+1.5 min`
- `ICEBERG` backfill (`pos_na_k` only, `2× T4`): `+0.2 min`
- `frag_v2 + substructure ana`: `+0.5 min`
- **Total extra runtime:** **`+10.0 min`** -> **`~65.0 min` total** (`12.0%` of the `540 min` Kaggle notebook limit).

---

## 5. Single Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`)

Cleared by fresh read-only independent reviewer (`rev-t2b-premerge`, swarm message `#60`, `VERDICT: PASS` with zero blockers/warnings at commit `daebf45d`; recorded in `reviewer_pass_record.md`). Evaluated **ONCE** with the locked v2 policy (`kmax=1, protect_top_m=2, gate_anchor=max_top5, gate_margin=1.0, insert_mode=spectral_insert, route_weight=0.5` intra-gen only, `M_gen=15, K_seed=5`) and **zero tuning on CASMI**.

Records:
- `pipeline/results/track2b_regio_v2/judge_casmi_condA_external.json` (official `judge.py dirs --casmi-locked` Condition A)
- `pipeline/results/track2b_regio_v2/casmi_external_lao.json` (paired LAO Condition A `H` + Condition B `G` + `Net@25%` / `Net@35%`)

| Dataset & Slice | Mode | `N` | `Base A` | `H_mrr25` (`nH`) | `H_top1` | `mean_gen` | `G_mrr25` (`Hit@25`) | **`Net@25%` [95% CI]** | **`Net@35%`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`casmi2022_transfer` `key172` (`unseen_noref_annotated`)** | `noref` | 172 | `0.5514` | `-0.0024` (`17`) | `0.0000` | `0.238` | `0.0078` (`2.3%`) | **`+0.0002 [-0.0021, +0.0026]`** | **`+0.0012`** |
| **`casmi2022_transfer` `pubchem_201` (`unseen_noref_pubchem_only`)** | `noref` | 201 | `0.3677` | **`-0.0039`** (`22`) | `0.0000` | `0.333` | `0.0000` (`0.0%`) | **`-0.0029 [-0.0046, -0.0015]`** | **`-0.0025`** |
| `casmi2022_transfer` `all` | `noref` | 468 | `0.5119` | `-0.0026` (`41`) | `0.0000` | `0.259` | `0.0064` (`1.9%`) | `-0.0004 [-0.0017, +0.0010]` | `+0.0005` |
| `casmi2022_transfer` `all` | `twins` | 468 | `0.5296` | `-0.0026` (`39`) | `0.0000` | `0.259` | `0.0064` (`1.9%`) | `-0.0003 [-0.0016, +0.0011]` | `+0.0006` |
| **`casmi2017` `all`** | `noref` | 164 | `0.6560` | `-0.0010` (`7`) | `0.0000` | `0.146` | `0.0315` (`9.8%`) | **`+0.0071 [+0.0034, +0.0112]`** | **`+0.0104`** |
| **`casmi2017` `all`** | `twins` | 164 | `0.7796` | `-0.0009` (`5`) | `0.0000` | `0.140` | `0.0315` (`9.8%`) | **`+0.0072 [+0.0036, +0.0113]`** | **`+0.0105`** |
| `casmi2017` `unseen_all` | `noref` | 49 | `0.6131` | `-0.0014` (`2`) | `0.0000` | `0.163` | `0.0272` (`8.2%`) | `+0.0058 [-0.0002, +0.0128]` | `+0.0086` |
| `casmi2017` `unseen_NOT_in_MSG_train` | `noref` | 29 | `0.5839` | `-0.0023` (`2`) | `0.0000` | `0.241` | `0.0460` (`13.8%`) | `+0.0097 [-0.0002, +0.0217]` | `+0.0146` |

**Comparison vs Prototype #1 (`regio-gen-crt1-d4-m25-30nov`):**
- On `casmi2022_transfer` `pubchem_201` (where Prototype #1 failed with `H = -0.0242`, `45` harmed, `mean_gen = 11.5`, `Net@25% = -0.0152`), Version 2 cut harm **`6.2×`** (`H = -0.0039`, below the `-0.005` floor; `H_top1 = 0.0000`; `hit25` unchanged `0.7214 -> 0.7214`; `mean_gen = 0.333`).
- On `casmi2017`, Version 2 achieved strictly positive `Net@25% = +0.0071 [+0.0034, +0.0112]` (`noref`) and `+0.0072 [+0.0036, +0.0113]` (`twins`) with `H_top1 = 0.0000` and `hit25` unchanged (`0.9329 -> 0.9329`).
- On Orbitrap `casmi2022_transfer` `key172`, the strict `+1.0` raw `sp_plus_f` gate (calibrated on timsTOF dev04) is conservative (`G = 0.0078`, `Net@25% = +0.0002 [-0.0021, +0.0026]`, `Net@35% = +0.0012`), keeping Condition A harm minimal (`H = -0.0024`, `H_top1 = 0.0000`, `hit25` unchanged `0.9240 -> 0.9240`).

