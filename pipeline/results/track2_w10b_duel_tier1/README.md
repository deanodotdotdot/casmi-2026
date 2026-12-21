# Wave 10-B: Track 2 Uncapped Multi-Parent + #36 Shift Tier-1 (#57) & Head-to-Head `C_i - K_1` LocalIsomerDuel (#56)

- **Branch:** `exp-w10b-duel-tier1`
- **Track:** Track 2 (Novel Candidate Discrimination & Placement)
- **Compute:** `0.0` GPU CUs (strict CPU-only run, `<= 4` cores under `nice -n 10`, `OMP_NUM_THREADS=1`), `0` CASMI files read.
- **Production code touched:** None (`git diff main -- pipeline/isomer_rank/` is empty — record-only archival).
- **Apples-to-apples baseline:** `reach_v3_p12_hygiene` (`#51a` `e180`-parent exclusion applied consistently to `build/track2_reach_v2/score_cache/` `live` pool, `v1` 5-fold OOF specialist, `REACH_V3_P12` tiered policy). Continuity deltas against unfiltered `reach_v3_p12` are also reported.

---

## Executive Verdicts

| Idea | Variant | Verdict | `np_annotated` `ΔNet@25%` vs `reach_v3_p12_hygiene` (`noref` / `twins`) | `enveda_0_4` `ΔNet@25%` (`noref`) | Cond A `H_top1` / Triggers | Reason / Gate (`+0.0015`) |
|---|---|---|---|---|---|---|
| **#57** | `idea57_t1_v1` (pure uncapped multi-parent Tier-1, 0 extra sim cost) | **INCONCLUSIVE / BELOW-GATE DROP** | **`+0.001338`** `[+0.0006, +0.0022]` (`+11/-0`) / **`+0.001338`** | **`+0.0022`** `[0.0, +0.0052]` | **`0.0000`** (`0` trig) | Genuine zero-harm, zero-loss (`+11/-0`), zero-extra-compute lift (`13/14 = 92.9%` Cond B precision), but `+0.00134 < +0.0015` gate. |
| **#57** | `idea57_t1_dd_v1` (`v1` + `dd_composite > 0` gate) | **DROP** | `+0.000730` `[+0.0002, +0.0013]` (`+6/-0`) / `+0.000730` | `+0.0015` `[0.0, +0.0037]` | **`0.0000`** (`0` trig) | Hard `dd_composite > 0` filter drops 5/13 true Tier-1 hits (`8/9` Cond B). |
| **#57** | `idea57_t1_v1_shift` (`#36` `v1_shift` + uncapped multi-parent Tier-1) | **INCONCLUSIVE / BELOW-GATE DROP** | **`+0.001482`** `[+0.0007, +0.0024]` (`+47/-20`) / **`+0.001455`** | **`+0.0035`** `[+0.0013, +0.0063]` | **`0.0000`** (`0` trig) | Rounds to `+0.0015` at 4dp (`+0.001482` / `+0.001455` unrounded `< +0.001500`), `timsbench -0.0015` (`+0/-1`), and requires `#36` parent GLACIER v2 sims at inference. |
| **#57** | `idea57_t1_dd_v1_shift` (`#36` `v1_shift` + `dd_composite > 0` Tier-1) | **INCONCLUSIVE / BELOW-GATE DROP** | `+0.001361` `[+0.0006, +0.0022]` (`+46/-20`) / `+0.001333` | **`+0.0035`** `[+0.0013, +0.0063]` | **`0.0000`** (`0` trig) | Below `+0.0015` gate (`+0.00136 < +0.0015`). |
| **#56** | `idea56_duel5` (5 `C_i - K_1` per-pol/hiCE/rk/f2/n_spec features) | **DROP** | **`+0.0000`** `[-0.0001, +0.0001]` (`+4/-2`) / `+0.0000` | `+0.0001` `[0.0, +0.0002]` | **`0.0000`** | No-op (`OOF AP 0.7253 -> 0.7250`); collinear with existing `*_minus_maxk` & `sp_minus_top1k`. |
| **#56** | `idea56_duel6` (5 `C_i - K_1` features + `dd_composite`) | **DROP** | **`+0.0000`** `[-0.0001, +0.0001]` (`+4/-3`) / `+0.0000` | `+0.0001` `[0.0, +0.0002]` | **`0.0000`** | No-op (`OOF AP 0.7253 -> 0.7253`); 4/6 monotone logistic weights hit `0.0000`. |
| **#56+#57** | `idea56_57_combo` (`duel6` + nested `dd > 0` Tier-1) | **DROP** | `+0.0006` `[+0.0002, +0.0012]` (`+9/-3`) / `+0.0006` | `+0.0016` `[0.0, +0.0038]` | **`0.0000`** | Below `+0.0015` gate; worse than `idea57_t1_v1` alone. |

---

## 1. Shared CPU GLACIER v2 Simulation Cache (`build_duel_sim_cache.py`)

- Built `35,828` normalized spectra (`570` harvested from read-only `build/glacier_v2/simulations_{pos,neg}/`, `35,258` simulated on 4 CPU cores under `nice -n 10` with `OMP_NUM_THREADS=1` in `810.0 s`):
  - `pos/35 eV`: `22,965` | `neg/35 eV`: `8,590` | `pos/60 eV` (high-CE `>= 40 eV` molecules): `4,273`
  - Covers `100%` of `#36` top-12 grounded candidates + parents, `100%` of `K_1` (Cond A & Cond B), top-6 `C_i` on all `np_0_4` molecules, and top-2 `C_i` on `gnps_timstof_stress`.

---

## 2. Part 1 — Idea #57: Uncapped Multi-Parent + `#36` Shift Zero-Harm Tier-1 Place-1 Promotion

Script: [`run_part1_idea57_tier1.py`](run_part1_idea57_tier1.py) | Report: [`part1_idea57_report.json`](part1_idea57_report.json)

### 2.1 Strict 5-Fold Nested OOF Protocol & `#51a` Sensitivity
- Swept `tau_t1 in {0.96, 0.97, 0.98}` × `margin_t1 in {2.5, 3.0}` (+ `OFF`) on `!promoted` queries with an **inner-fold hard veto** rejecting any config with `n_triggers_A > 0` in `noref` OR `twins` (`P2.assert_no_selection_leak` verified on all inner-OOF dicts).
- **`#51a` `e180`-parent exclusion sensitivity (`tau=0.96, margin=2.5`, multi-parent, `!promoted`):**
  - Unfiltered `reach_v3_p12` (`noref` & `twins`): `0` Cond A triggers (`H_top1 = 0.0000`), `13` Cond B triggers -> **`12/13` hits (`92.3%`)**.
  - `#51a`-filtered `reach_v3_p12_hygiene` (`noref` & `twins`): `0` Cond A triggers (`H_top1 = 0.0000`), `14` Cond B triggers -> **`13/14` hits (`92.9%`)** (filtering `e180` noise slightly sharpens the OOF specialist, adding 1 clean hit with 0 Cond A triggers).
- **Held-out outer-fold triggers:**
  - `idea57_t1_v1`: `0` Cond A triggers (`noref` & `twins`), `H_top1 = 0.0000` exact, `14` Cond B triggers -> **`13/14` hits**.
  - `idea57_t1_v1_shift`: `0` Cond A triggers (`noref` & `twins`), `H_top1 = 0.0000` exact, `12` Cond B triggers -> **`11/12` hits**.
  - `idea57_t1_dd_v1_shift`: `0` Cond A triggers (`noref` & `twins`), `H_top1 = 0.0000` exact, `11` Cond B triggers -> **`10/11` hits**.

### 2.2 Paired Bootstrap Diffs (`10,000` resamples, 95% CIs)

#### vs `reach_v3_p12_hygiene` (primary apples-to-apples baseline: `np_annotated = 0.030972 noref / 0.031220 twins`)

| Variant | Mode | `np_annotated` (`N=1028`) | `enveda_0_4` (`N=168`) | `timsbench` (`N=17`) | `np_cho` (`N=717`) | `dev_pubchem_only` (`N=501`) |
|---|---|---|---|---|---|---|
| `idea57_t1_v1` | `noref` | `+0.0013 [+0.0006, +0.0022]` (`+11/-0`) | `+0.0022 [0.0, +0.0052]` | `+0.0000 [0.0, 0.0]` | `+0.0007 [+0.0002, +0.0014]` | `+0.0002 [0.0, +0.0007]` |
| `idea57_t1_v1` | `twins` | `+0.0013 [+0.0006, +0.0022]` (`+11/-0`) | `+0.0022 [0.0, +0.0052]` | `+0.0000 [0.0, 0.0]` | `+0.0007 [+0.0002, +0.0014]` | `+0.0002 [0.0, +0.0007]` |
| `idea57_t1_v1_shift` | `noref` | `+0.0015 [+0.0007, +0.0024]` (`+47/-20`) | `+0.0035 [+0.0013, +0.0063]` | `-0.0015 [-0.0044, 0.0]` | `+0.0010 [+0.0003, +0.0017]` | `+0.0004 [-0.0004, +0.0012]` |
| `idea57_t1_v1_shift` | `twins` | `+0.0015 [+0.0007, +0.0023]` | `+0.0033 [+0.0011, +0.0061]` | `-0.0015 [-0.0044, 0.0]` | `+0.0009 [+0.0002, +0.0016]` | `+0.0005 [-0.0002, +0.0013]` |
| `idea57_t1_dd_v1_shift` | `noref` | `+0.0014 [+0.0006, +0.0022]` (`+46/-20`) | `+0.0035 [+0.0013, +0.0063]` | `-0.0015 [-0.0044, 0.0]` | `+0.0010 [+0.0003, +0.0017]` | `+0.0004 [-0.0004, +0.0012]` |
| `idea57_t1_dd_v1_shift` | `twins` | `+0.0013 [+0.0006, +0.0022]` | `+0.0033 [+0.0011, +0.0061]` | `-0.0015 [-0.0044, 0.0]` | `+0.0009 [+0.0002, +0.0016]` | `+0.0005 [-0.0002, +0.0013]` |

#### vs `reach_v3_p12` (continuity baseline)

| Variant | Mode | `np_annotated` | `enveda_0_4` | `timsbench` | `np_cho` | `dev_pubchem_only` |
|---|---|---|---|---|---|---|
| `idea57_t1_v1` | `noref` | `+0.0013 [+0.0005, +0.0022]` | `+0.0023 [-0.0001, +0.0053]` | `+0.0015 [0.0, +0.0044]` | `+0.0006 [-0.0001, +0.0014]` | `+0.0003 [-0.0002, +0.0010]` |
| `idea57_t1_v1` | `twins` | `+0.0014 [+0.0006, +0.0023]` | `+0.0025 [+0.0001, +0.0054]` | `+0.0015 [0.0, +0.0044]` | `+0.0007 [+0.0001, +0.0015]` | `+0.0003 [-0.0002, +0.0010]` |
| `idea57_t1_v1_shift` | `noref` | `+0.0015 [+0.0007, +0.0024]` | `+0.0036 [+0.0013, +0.0064]` | `+0.0000 [0.0, 0.0]` | `+0.0009 [+0.0002, +0.0016]` | `+0.0004 [-0.0003, +0.0013]` |
| `idea57_t1_v1_shift` | `twins` | `+0.0015 [+0.0007, +0.0024]` | `+0.0036 [+0.0013, +0.0064]` | `+0.0000 [0.0, 0.0]` | `+0.0009 [+0.0003, +0.0016]` | `+0.0005 [-0.0002, +0.0014]` |

- **Official `judge.py` records:**
  - `judge_lao_idea57_t1_v1_{noref,twins}_dev04.json`: **`KEEP` / `KEEP`**; `judge_dirs_idea57_t1_v1_condA_vs_hyg_dev04.json`: **`INCONCLUSIVE`** (`+0.0000 [+0.0000, +0.0000]`, `+0/-0`, `H_top1 = 0.0000`).
  - `judge_lao_idea57_t1_v1_shift_{noref,twins}_dev04.json`: **`KEEP` / `KEEP`**; `judge_dirs_idea57_t1_v1_shift_condA_vs_hyg_dev04.json`: **`INCONCLUSIVE`** (`+0.0000 [-0.0001, +0.0001]`, `H_top1 = 0.0000`).
  - `judge_lao_idea57_t1_dd_v1_shift_{noref,twins}_dev04.json`: **`KEEP` / `KEEP`**; `judge_dirs_idea57_t1_dd_v1_shift_condA_vs_hyg_dev04.json`: **`INCONCLUSIVE`** (`+0.0000 [-0.0001, +0.0001]`, `H_top1 = 0.0000`).
- **Assessment:** Strict unrounded `ΔNet@25%` vs `reach_v3_p12_hygiene` is `+0.001338` (`idea57_t1_v1`), `+0.001361` (`idea57_t1_dd_v1_shift`), and `+0.001482` (`idea57_t1_v1_shift`, `0.000018` shy of `+0.001500`). Left unwired per strict gate discipline, while noting that zero-cost `idea57_t1_v1` (`+11/-0`, `0` Cond A triggers, `0` extra inference compute) is a clean, reproducible `+0.00134` option if the coordinator ever relaxes the `+0.0015` threshold for zero-cost placement rules.

---

## 3. Part 2 — Idea #56: Head-to-Head `C_i - K_1` Per-Polarity & High-CE Margin Specialist (`LocalIsomerDuel`)

Script: [`run_part2_idea56_duel.py`](run_part2_idea56_duel.py) | Report: [`part2_idea56_report.json`](part2_idea56_report.json)

- Engineered 6 strictly `monotone_cst = +1` paired `(C_i - K_1)` features (`ranker_margin_vs_K1`, `flare2_maxsim_margin`, `worst_polarity_margin`, `high_ce_glacier_margin`, `n_spectra_beating_K1`, `dd_composite`) inside `LocalIsomerSpecialist` (`72,410` sim-matched rows, `18,990` dual-polarity rows, `11,992` high-CE `e60` rows; pure-NumPy `monotone_hgbr.json` export parity `max |dp| = 0.00e+00`).
- **5-fold OOF discrimination (`#51a`-filtered live pool):**
  - `noref` NP AP: `0.7253` (`v1`) -> `0.7250` (`duel5`) / `0.7253` (`duel6`)
  - `twins` NP AP: `0.7252` (`v1`) -> `0.7249` (`duel5`) / `0.7253` (`duel6`)
  - Monotone logistic weights on the 6 new features: `ranker_margin_vs_K1 = 0.0`, `flare2_maxsim_margin = 0.0`, `worst_polarity_margin = 0.0`, `high_ce_glacier_margin = 0.0`, `n_spectra_beating_K1 = 0.020695`, `dd_composite = 0.0` (all `>= 0` verified).
- **Paired Bootstrap Diffs vs `reach_v3_p12_hygiene` (`10,000` resamples):**
  - `idea56_duel5`: `np_annotated = +0.0000 [-0.0001, +0.0001]` (`+4/-2`), `enveda_0_4 = +0.0001 [0.0, +0.0002]`, `timsbench = +0.0000`, `np_cho = +0.0000`, `dev_pubchem_only = -0.0000`.
  - `idea56_duel6`: `np_annotated = +0.0000 [-0.0001, +0.0001]` (`+4/-3`), `enveda_0_4 = +0.0001 [0.0, +0.0002]`, `timsbench = +0.0000`, `np_cho = +0.0000`, `dev_pubchem_only = -0.0001 [-0.0003, 0.0]`.
  - Official `judge.py`: `lao = KEEP` (both modes, `Net@25% = 0.0310`), `dirs_vs_hyg = INCONCLUSIVE` (`+0.0000`).
- **Root cause of DROP:** `LocalIsomerSpecialist` (`v1`) already includes `sp_minus_top1k`, `sp_minus_maxk`, `glacier_minus_maxk`, `rk_minus_maxk`, `flare1_minus_maxk`, `flare2_minus_maxk`, and `n_chans_beat_maxk`. Under monotone `+1` constraints, paired `(C_i - K_1)` margins are collinear with existing `*_minus_maxk` / `sp_minus_top1k` features (4/6 logistic weights collapse to `0.0`), and simulated `e35`/`e60` per-polarity/high-CE GLACIER margins add zero incremental discrimination beyond the multi-energy hybrid `glacier_v2` channel. Because `v1_duel6` is a `+0.0000` no-op over `v1`, re-scoring `#40a`'s 2,923 isolated fallback pairs (already `DROP` at `+0.00023` in W8-B) cannot clear `+0.0015` and was skipped to avoid wasted CPU time.

---

## 4. Proposed `graveyard.jsonl` Lines (for Integrator)

```json
{"id": "w10b-local-isomer-duel-04dec", "date": "2026-12-04", "track": "track2", "idea": "#56 Head-to-Head C_i - K_1 Per-Polarity & High-CE Margin Specialist (LocalIsomerDuel)", "verdict": "DROP", "reason": "6 strictly monotone +1 paired (C_i - K_1) features (ranker_margin_vs_K1, flare2_maxsim_margin, worst_polarity_margin, high_ce_glacier_margin, n_spectra_beating_K1, dd_composite) trained on 35,828 CPU GLACIER v2 e35/e60 simulations yield +0.0000 [-0.0001, +0.0001] np_annotated Net@25% vs reach_v3_p12_hygiene (OOF AP 0.7253->0.7253, 4/6 monotone logistic weights collapse to 0.0 due to collinearity with existing *_minus_maxk and sp_minus_top1k features).", "record": "pipeline/results/track2_w10b_duel_tier1/README.md", "branch": "exp-w10b-duel-tier1"}
{"id": "w10b-tier1-multiparent-shift-04dec", "date": "2026-12-04", "track": "track2", "idea": "#57 Uncapped Multi-Parent + #36 Shift Zero-Harm Tier-1 Place-1 Promotion", "verdict": "INCONCLUSIVE", "reason": "Strict 5-fold nested OOF with inner-fold hard veto on Cond A triggers>0 (noref OR twins) achieves 0 Cond A triggers (H_top1=0.0000 exact) and 13/14 (92.9%) Cond B hits on reach_v3_p12_hygiene, lifting np_annotated Net@25% by +0.001338 [+0.0006, +0.0022] (+11/-0, enveda +0.0022) at 0 extra compute (idea57_t1_v1) and +0.001482 [+0.0007, +0.0024] (enveda +0.0035) with #36 v1_shift (+0.001361 with hard dd_composite>0 gate) — all strictly below the unrounded +0.001500 keep gate.", "record": "pipeline/results/track2_w10b_duel_tier1/README.md", "branch": "exp-w10b-duel-tier1"}
```
