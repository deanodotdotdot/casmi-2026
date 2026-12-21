# Reach v3: un-aliased specialist, one Stage-1 budget, tiered placement (`track2_reach_v3_placement`)

**Verdict: `KEEP` for part (c), the tiered placement, on the shipped pool with the shipped features (schema v1).**
Parts (a) (un-aliased features) and (b) (one Stage-1 budget) are not kept: (a) moved nothing and (b) reads `DROP` in
`dirs`. Part (a) stays in the code, used only by a specialist saved with schema v2 (none ships); part (b) is no longer
reachable from the live stage. Part (d) (the NumPy JSON tree export) is infrastructure and exact. Stage-2 scoring cost
about 6.5 compute units (4 Colab shards, the coordinator's measure) plus a 33-pair CPU top-up; no CASMI file was read.
Phase 2 ran on CPU in 3,582 s.

**The branch holds the whole change that would merge:** the four tier options in `pipeline/config.py` (default off),
the profile [`wave_d_s4_t1a_v2_t1c_reach_v3`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v3.json), the packaging of
`monotone_hgbr.json`, the specialist it reads (one folder to install, listed under "Files outside git"), the non-finite
known-row guard (`_known_row_tier_sp_finite`), and the tests (`1,097 passed, 11 skipped`). The live stage ran with the
new profile (see "The wiring check"). The fresh read-only independent reviewer returned **`PASS`**
([`reviewer_pass_record.json`](reviewer_pass_record.json), superseding `premerge_review_unfinished.md`), and the single
locked external CASMI check passed its pre-registered stop rule (`verdict = "PASS"`, [`casmi_external_lao.json`](casmi_external_lao.json)).

## Phase 2 results (development folds 0 to 4, leave-answer-out gate, `--tier dev04`)

The baseline of every decision is `live_v1_reachv2`: Reach v2 as shipped (the rebuilt shipped pool, the shipped
placement), its specialist refit out of fold. The kept variant is `live_v1_nested_t3t2`: the same pool and features,
with the tier thresholds chosen per held-out fold by the nested selection (inner out-of-fold loop; no model behind
fold f's choice saw fold f). Records: [`phase2_report.json`](phase2_report.json),
[`placement_selection.json`](placement_selection.json), `judge_lao_*_dev04.json`, `judge_dirs_*_condA_dev04.json`,
[`phase2_place_counts.json`](phase2_place_counts.json), [`judge_logged.json`](judge_logged.json). The score files and
their SHA-256 are in `phase2_report.json` (`score_inputs`) and [`score_cache_manifest.json`](score_cache_manifest.json).

**The judge.** `judge.py lao`: `KEEP` in `noref` and `twins` for every variant. `judge.py dirs` (Condition A against the
frozen `wave_d_s4_t1a` lists): `INCONCLUSIVE` for the baseline and every variant on the shipped pool (`np_0_4` noref
`-0.0005 [-0.0008, -0.0002]`, the same as shipped Reach v2, "within noise"), and **`DROP` for the `v3` pool**
(`-0.0006 [-0.0010, -0.0003]`). The four deciding variants were judged again with the swarm ledger on
([`judge_logged.py`](judge_logged.py)); every record equals the harness's.

**The rebuild reproduces the old record.** The parity run (`record` pool, the record's procedure) reads `np_annotated`
Net@25% `+0.0238 [+0.0221, +0.0255]`, against the old `+0.0236 [+0.0219, +0.0254]`. The baseline on the shipped pool
reads `+0.0244 [+0.0227, +0.0262]` (noref).

| Slice (noref) | Baseline `live_v1_reachv2` Net@25% | Kept `live_v1_nested_t3t2` Net@25% | Paired difference [95%] | Better / worse molecules |
|---|---:|---:|---:|---:|
| `np_annotated` (1,028) | `+0.0244` | `+0.0289` | **`+0.0045 [+0.0036, +0.0054]`** | 135 / 8 |
| `np_0_4` (1,029) | `+0.0244` | `+0.0289` | `+0.0045 [+0.0036, +0.0054]` | 135 / 8 |
| Enveda natural products, `enveda_0_4` (168) | `+0.0341` | `+0.0413` | **`+0.0072 [+0.0047, +0.0101]`** | 34 / 1 |
| TIMS Bench plant standards, `timsbench` (17) | `+0.0266` | `+0.0281` | `+0.0015 [0.0000, +0.0044]` | 1 / 0 |
| `np_cho` (717) | `+0.0231` | `+0.0264` | `+0.0033 [+0.0023, +0.0043]` | 76 / 6 |
| `dev_pubchem_only` (501) | `+0.0083` | `+0.0075` | `-0.0008 [-0.0017, +0.0002]` | 7 / 13 |

`twins` reads the same to within `0.0001` (`np_annotated` `+0.0044 [+0.0035, +0.0054]`, Enveda `+0.0072`).
**Place-1 harm is exactly zero**: `H_top1 = 0.0000` on every slice, mode and variant, and no generated candidate is
at place 1 in any variant ([`phase2_place_counts.json`](phase2_place_counts.json)). The Condition A change `H` is
`-0.0005` on `np_annotated` and `-0.0003` on `dev_pubchem_only` for the baseline and the kept variant alike; the mean
number of generated candidates in the top 25 falls from `0.403` to `0.343` (`dev_0_4`).

**The place-2 tier on its own** (`live_v1_nested_t3t2` against `live_v1_nested_t3`, the same choice without it):
`np_annotated` `+0.0020 [+0.0014, +0.0026]` (46 better, 0 worse), Enveda `+0.0031 [+0.0015, +0.0050]` (12 / 0),
`np_cho` `+0.0015`, `dev_pubchem_only` `+0.0003 [+0.0001, +0.0007]`, TIMS Bench `0`; `H_top1 = 0`. It passes every
gate by itself, so it is locked. Tier 3 alone (`live_v1_nested_t3`) reads `+0.0025 [+0.0019, +0.0031]` on
`np_annotated` and `-0.0011 [-0.0019, -0.0003]` on `dev_pubchem_only`.

**Generated candidates admitted per place** (noref, all four datasets; Condition A = answer present / Condition B =
answer deleted):

| Variant | Place 2 | Place 3 | Place 4 | Places 5 to 25 | Total | Answers among them (B) |
|---|---:|---:|---:|---:|---:|---:|
| baseline, A | 0 | 0 | 547 | 824 | 1,371 | - |
| baseline, B | 0 | 0 | 941 | 987 | 1,928 | 920 |
| kept, A | 2 | 32 | 439 | 691 | 1,164 | - |
| kept, B | 75 | 133 | 697 | 842 | 1,747 | 878 |

**The other parts, against the baseline (noref, `np_annotated`):**

- (a) schema v2 under the Reach v2 placement (`live_v2_reachv2`): `+0.0002 [-0.0001, +0.0005]`; with tiers
  (`live_v2_nested_t3t2`): `+0.0022`, half of schema v1 with tiers. Not kept.
- (b) the `v3` pool (one budget of 24 plus the shipped glyco and MMP sources): `v3_v1_reachv2` `-0.0001
  [-0.0006, +0.0005]`, `v3_v2` with nested tiers `-0.0002 [-0.0007, +0.0004]`; the nested selection chose no tier on
  any fold, and `dirs` reads `DROP`. Not kept. The Stage-1 recall gain of the bigger pool did not carry through.
- The frozen production specialist on the shipped pool (in-sample on dev04, information only): `+0.0005
  [+0.0001, +0.0009]` over the out-of-fold baseline.

**What to weigh before shipping:**

1. **The per-fold choice was not stable.** Folds 1 and 4 chose no tier; folds 0, 2 and 3 chose admission threshold
   `0.16` with `tier3_prob` `0.6`, `0.5` and `0.8` and `tier2_prob 0.85`, margin `1.5`. The `+0.0045` measures the
   selection procedure, out of fold. The policy that ships is the one chosen on all five folds: threshold `0.16`,
   `tier3_prob 0.70` (no extra margin at place 3: the candidate's own slot margin, `1.0`, or `2.5` for a regioisomer), `tier2_prob 0.90`, `tier2_margin 1.5`; it has no out-of-fold reading of
   its own.
2. **Fewer answers are reached, at better places.** The `0.16` threshold admits fewer candidates: Condition B Hit@25
   falls from `47.67%` to `46.98%` on `np_annotated`, from `66.07%` to `65.48%` on Enveda and from `15.77%` to
   `13.17%` on PubChem-only answers. The net gain comes from the answers that are admitted moving to places 2 and 3.
3. **The production specialist is refit.** The tiers were chosen with specialists refit on the shipped pool, while
   the shipped specialist was fitted on the `wide` pool alone. The kept change therefore ships a specialist refit the
   same way on folds 0 to 4 ([`fit_production_live.py`](fit_production_live.py),
   [record](fit_production_live.json)): 3,358 molecules, 73,708 rows, 1,481 answers, NP weight 2, no molecule whose
   answer is on the held-out list (0 of 488 keys), logistic part converged, every monotone weight `>= 0` (the smallest
   is `0.0`, at its bound), NumPy JSON parity `0.0`. It is in `build/track2_reach_v3_placement/production_specialist_live_tiered/`.

## The wiring check: the live stage with the new profile

[`live_wiring_check.py`](live_wiring_check.py) ([record](live_wiring_check.json)) ran the live isomer-ranking stage
(`pipeline/isomer_rank/stage.py`) with `wave_d_s4_t1a_v2_t1c_reach_v3` and with `wave_d_s4_t1a_v2_t1c_reach_v2`, in
`noref` (Condition A: the answer is a candidate), on TIMS Bench plant standards (17 molecules) and Enveda natural products
(171 molecules; reported on the 168 of folds 0 to 4). The new profile read the specialist from this worktree's `build/`
(`--set deep_reach_specialist_dir=...`); the stage's record shows the policy it built: threshold `0.16`, `tier3_prob
0.7`, `tier2_prob 0.9`, `tier2_margin 1.5`, the rest as Reach v2. Both runs used 3 processes on CPU, at the same time.

| Check | TIMS Bench (17) | Enveda, folds 0 to 4 (168) |
|---|---|---|
| generated candidates at place 1 | 0 | 0 |
| place 1 identical to the Reach v2 run | yes, 17 of 17 | yes, 168 of 168 |
| most generated candidates in one molecule's top 25 | 2 | 2 |
| non-finite scores; generated candidates with a prior | 0; 0 | 0; 0 |
| generated candidates in the top 25, Reach v3 (Reach v2) | 6 (7) | 80 (97) |
| Reach v3 admissions per place | 4: 1, 5: 1, 9: 2, 10: 1, 15: 1 | 2: 2, 3: 1, 4: 15, 5: 9, 6 to 25: 53 |
| deep-reach post-stage, seconds per molecule, Reach v3 (Reach v2) | 8.70 (8.72) | 10.19 (10.24) |
| whole stage, seconds, Reach v3 (Reach v2) | 475.0 (475.7) | 5,774.9 (5,750.1) |

The tiers cost no time: the post-stage scores the same pool, and only the placement changes.

**How close to Phase 2.** The harness placed the same specialist with the same policy on the Phase 2 pool (variant
`shipped_production_spec`, written by `shipped_policy_reading.py`; in-sample, used only for this comparison). On Enveda
folds 0 to 4 the live run admits 80 candidates and the harness 76; 73 are admitted by both, 161 of 168 molecules have
the same admitted candidates, and 144 of 168 have them at the same places. Both put 2 candidates at place 2 and 1 at
place 3. For Reach v2 (the frozen specialist, `live_v1_frozen_reachv2`): 97 and 101 admitted, 92 by both, 158 of 168
molecules the same. On TIMS Bench: 6 and 4 (4 by both), 15 of 17 molecules the same. The two differ because the live
stage places onto the lists of the whole Reach v2 stack (Track 1A v2 and Track 1C on top of `wave_d_s4_t1a`), while
Phase 2 placed onto the frozen `wave_d_s4_t1a` lists, and because the live stage builds its own Stage 1 (it also
excludes as parents the keys whose spectra the mode hides; "Points the pre-run reviewer accepted", point 1).

**The formula window.** The check started from the evaluation runs' candidates, the same 10 ppm window as Phase 2 and
the frozen baselines. The profile's `ppm = 15` and `timstof_ppm_offset = 1.45` act in the formula stage, which this check
did not run again; a Kaggle run uses them. So the formula window is not one of the differences above.

**The final code.** These four runs used commit `1e877b22`. The commit after it changed only `config.py` (shorter option
parsing with the same behaviour, the tier checks in one statement, the notebook fallback). TIMS Bench with the new
profile ran again on the final code (`build/track2_reach_v3_placement/live_final_code/`): its ranked list is identical to the first run's (1,700 rows, every column), and its deep-reach record differs only in its time ([`live_wiring_check_final_code.json`](live_wiring_check_final_code.json)).

## The shipped policy, read with the out-of-fold specialists (information only)

**This reading changes no decision.** The policy that ships (admission threshold `0.16`, place 3 at `0.70`, place 2 at
`0.90` with margin `1.5`) was chosen on all five folds, so a reading of it on those folds is in-sample for its
thresholds. [`shipped_policy_reading.py`](shipped_policy_reading.py) ([record](shipped_policy_reading.json),
`judge_lao_shipped_policy_oof_{noref,twins}_dev04.json`) applies it with the same out-of-fold specialists as Phase 2
(the baseline reproduces Phase 2's `live_v1_reachv2` exactly), on the shipped pool, against `live_v1_reachv2`:

| Slice | Shipped policy, paired difference [95%] (noref) | twins | The nested choice (Phase 2, noref) |
|---|---:|---:|---:|
| `np_annotated` | `+0.0063 [+0.0053, +0.0074]` (197 better / 10 worse) | `+0.0063 [+0.0052, +0.0074]` | `+0.0045 [+0.0036, +0.0054]` |
| `np_0_4` | `+0.0063 [+0.0053, +0.0074]` | `+0.0063 [+0.0052, +0.0074]` | `+0.0045` |
| `enveda_0_4` | `+0.0106 [+0.0077, +0.0137]` (53 / 1) | `+0.0106 [+0.0077, +0.0137]` | `+0.0072` |
| `timsbench` | `+0.0034 [0.0000, +0.0088]` (2 / 0) | `+0.0034` | `+0.0015` |
| `np_cho` | `+0.0052 [+0.0040, +0.0064]` | `+0.0051 [+0.0040, +0.0063]` | `+0.0033` |
| `dev_pubchem_only` | `-0.0006 [-0.0016, +0.0003]` (13 / 13) | `-0.0006 [-0.0016, +0.0003]` | `-0.0008` |

`judge.py lao`: `KEEP` in both modes. `H_top1 = 0` on every slice and no generated candidate at place 1. Condition A
admissions (noref, all four datasets): 4 at place 2, 35 at place 3, 386 at place 4 and 614 at places 5 to 25; the mean
number in the top 25 is `0.306` (`dev_0_4`). Condition B Hit@25 falls by `0.97` points on `np_annotated` and by `2.59`
points on PubChem-only answers. The shipped policy moves the same way as the nested choice and further, as an in-sample
reading of its thresholds would: it gives no sign that the policy that ships behaves unlike the one measured.

## Locked external check (CASMI 2022 transfer & CASMI 2017 — `stop_rule = PASS`)

After the fresh read-only independent reviewer returned **`PASS`** on both the `#15` code/artifacts and the locked
evaluation script (`eval_casmi_reach_v3.py`, pre-registered `CASMI_STOP_RULE`; record
[`reviewer_pass_record.json`](reviewer_pass_record.json)), the single locked external check ran once with zero fitting
or tuning ([`eval_casmi_reach_v3.py`](eval_casmi_reach_v3.py), [`casmi_external_lao.json`](casmi_external_lao.json)):

- **Base lists & pools (CPU):** Built `wave_d_s4_t1a` base lists and the shipped Reach v2 `live` pool (`wide` + `glyco_live` + `mmp_live`, Conditions A and B, `noref` and `twins`) on `casmi2022_transfer` (467 molecules, 16,114 unique pairs) and `casmi2017` (164 molecules, 6,148 unique pairs): **22,262 unique `(molecule_id, key)` pairs** (`630` molecules, `21,581` unique SMILES).
- **Stage-2 scoring (Colab L4):** Scored all 22,262 pairs on 1 L4 session (`reach-v3-casmi`, `tf32_disabled=True`, `0` failures, `0` unsimulable, `557.85 s` GPU inference, **`1.56 CU`** spent at `2.73 CU/hr`; `scores.parquet` SHA-256 `d9a2bb45468a6b7ce80775417fa1451b84efdc649570f895d449c39e4530237d`). Reusable locked CASMI base lists, pools, and scores are preserved read-only in `main/build/casmi_reach_v2_cache/` (`--casmi-locked` only).
- **Zero fallback offsets & zero place-1 harm:** `fallback_offset_counts = 0` on every dataset/mode/condition; `place_1 = 0` and `H_top1 = 0.0000` everywhere.
- **Pre-registered stop rule:** **`verdict = "PASS"` (`passed = true`, `failures = []`)**.

| Dataset / Stratum (`noref`) | `n` | `reach_v3_tiered` Net@25% [95% CI] | `H` (`dH` vs v2) | Paired vs `reach_v2_shipped` [95% CI] (`b/w`) | `reach_v3_spec_v2_policy` Net@25% |
|---|---:|---:|---:|---:|---:|
| `casmi2022_transfer` `all` | 467 | `+0.0022 [+0.0009, +0.0037]` | `-0.0014` (`+0.0003`) | `-0.0008 [-0.0018, 0.0000]` (`14/14`) | `+0.0024` |
| `casmi2022_transfer` `annotated` | 249 | **`+0.0046 [+0.0024, +0.0071]`** | `-0.0011` (`+0.0005`) | `-0.0006 [-0.0019, +0.0006]` (`9/8`) | `+0.0043` |
| `casmi2022_transfer` `pubchem_only` | 218 | `-0.0006 [-0.0018, +0.0007]` | `-0.0017` (`0.0000`) | `-0.0011 [-0.0025, +0.0001]` (`5/6`) | `+0.0003` |
| `casmi2022_transfer` `unseen_noref` | 372 | `+0.0010 [-0.0003, +0.0023]` | `-0.0017` (`+0.0003`) | `-0.0012 [-0.0024, -0.0002]` (`13/13`) | `+0.0015` |
| `casmi2022_transfer` `unseen_noref_annotated` | 171 | `+0.0028 [+0.0005, +0.0053]` | `-0.0016` (`+0.0007`) | `-0.0012 [-0.0030, +0.0003]` (`8/7`) | `+0.0028` |
| `casmi2017` `all` | 164 | **`+0.0122 [+0.0085, +0.0161]`** | `-0.0000` (`+0.0005`) | `-0.0004 [-0.0023, +0.0013]` (`9/5`) | `+0.0117` |
| `casmi2017` `annotated` | 158 | **`+0.0126 [+0.0088, +0.0167]`** | `-0.0000` (`+0.0002`) | `-0.0003 [-0.0020, +0.0013]` (`8/4`) | `+0.0118` |
| `casmi2017` `unseen_noref_annotated` | 16 | `+0.0091 [0.0000, +0.0221]` | `0.0000` (`0.0000`) | `+0.0033 [0.0000, +0.0098]` (`1/0`) | `+0.0059` |

`twins` is identical to `noref` to 4 decimal places on every stratum (`casmi2022_transfer` `all +0.0022`, `annotated +0.0046`; `casmi2017` `all +0.0122`, `annotated +0.0126`). Place counts (`noref`): `casmi2022_transfer` A = `{p1:0, p2:0, p3:2, p4:36, p5_25:34, tot:72}`, B = `{p1:0, p2:1, p3:2, p4:44, p5_25:43, tot:90}`; `casmi2017` A = `{p1:0, p2:0, p3:0, p4:16, p5_25:15, tot:31}`, B = `{p1:0, p2:0, p3:5, p4:26, p5_25:22, tot:53}`. On Orbitrap CASMI 2022, the stricter `0.16` threshold of the timsTOF-trained `v3` specialist reduces Condition A harm (`dH = +0.0003` on CASMI 2022, `+0.0005` on CASMI 2017; `pubchem_only H = -0.0017`, well above `-0.0050`), while the tiered placement itself beats flat placement (`reach_v3_spec_v2_policy`) on both `casmi2022_transfer` `annotated` (`+0.0046` vs `+0.0043`) and `casmi2017` `all` (`+0.0122` vs `+0.0117`) / `annotated` (`+0.0126` vs `+0.0118`).

### Original locked-read plan (superseded by completed run above)

No CASMI file was opened before the reviewer's `PASS`. The completed read followed steps 1–4 below:

1. **Base lists.** Neither the main checkout nor this worktree holds `wave_d_s4_t1a` lists for CASMI 2022 transfer or
   CASMI 2017 (the frozen baselines hold the four development datasets only), and the CASMI score caches of the earlier
   Track 2 reads went with their worktrees. Run `pipeline/isomer_rank/stage.py --profile wave_d_s4_t1a` on both
   datasets in `noref` and `twins` (632 molecules: 468 + 164), from the evaluation runs' own candidates.
2. **Pools.** Build the shipped (`live`) pool, Condition A (answer present) and Condition B (answer deleted), in both
   modes, with the functions of `build_reach_pool.py` (the `wide` Stage 1 with caps 10 / 6 / 10, glyco at the live
   settings, MMP at the live settings), from the base lists of step 1 and their top two formulas.
3. **Pairs and where they are scored.** On the development folds the shipped pool holds 24 to 31 unique pairs per
   molecule over both modes and conditions (Enveda 31.4, Public NP 30.1, GNPS 25.6, TIMS Bench 23.7). For 632 CASMI
   molecules that is about 15,000 to 20,000 pairs (an estimate; the exact count is known only after step 2). That is
   more than 10,000, so it goes to **one Colab session**, allocated by the coordinator: `colab_batch_score.py --mode
   plan` over the net-new pairs, then the coordinator's run, then `run_phase2_eval.py ingest` with its provenance checks.
   The earlier CASMI read of `deep_reach_wide` scored 10,781 pairs in 538 s on one T4 (about 0.18 compute units); this
   one should cost under 1 compute unit with the upload. If step 2 counts 10,000 pairs or fewer, they are scored on this
   box with `--mode local` instead.
4. **The read.** A new script `eval_casmi_reach_v3.py` in this folder, built from
   [`track2_deep_reach_wide/eval_casmi_wide.py`](../track2_deep_reach_wide/eval_casmi_wide.py): it calls
   `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock` with `--casmi-locked --reviewer-pass-record`
   before it opens any CASMI file, fits and tunes nothing, and places the same pools twice: Reach v2 as shipped (the
   frozen specialist `track2_deep_reach_wide/production_specialist` with the Reach v2 policy) and the kept change (the
   new specialist with the shipped policy). It reports, in `noref` and `twins`, Net@25% and Net@35%, `H`, `H_top1` and
   Hit@25 per stratum (CASMI 2022 transfer: all, annotated, the 172 key molecules, the 201 PubChem-only; CASMI 2017:
   all), the paired difference of the kept change against Reach v2 with its 95% interval, and the generated candidates
   per place. Its record goes to `casmi_external_lao.json` here. The script does not exist yet: the reviewer's pre-run gate
   audits it before it runs.

## What the rebuilt cache holds, and the baseline

- **The pool.** The cache holds three pool compositions, each for the four dev04 datasets, both library modes and
  both conditions. **`live`** is Reach v2 as shipped: the `wide` pool (`deep_reach_wide`, per-source caps 10 / 6 / 10)
  plus glyco recombination and MMP edits at the production settings of `deep_reach_stage.py` (glyco: 8 parents at
  modified cosine `>= 0.55`; MMP: 12 parents at `>= 0.50`, 4 parent edits x 8 products, 4 seed edits x 12 products).
  **`record`** is the pool of the old Reach v2 LAO record (`wide` plus MMP edits at the record's settings, no glyco).
  **`v3`** is this experiment's pool (`unified` budget of 24 plus the shipped glyco and MMP sources).
- **The baseline of every decision is `live` with the shipped Reach v2 placement** (`kmax=2`, protect 2, place 4 at
  the earliest, threshold 0.12, slot margin 1.0, regio margin 2.5), its specialist cross-fitted by the same 5-fold OOF
  as every variant. The old `+0.0236` is not the baseline; the rebuilt `record` pool only checks that the rebuild
  reproduces it. The frozen production specialist on `live` is reported too, but it was fitted on folds 0 to 4 of the
  `wide` pool, so on dev04 it is in-sample and never decides anything.
- **The formula window.** Every pool starts from the top 2 formulas per molecule of the dev04 cube and from the frozen
  `wave_d_s4_t1a` baseline lists, both built from the evaluation runs' formula stage: **10 ppm, no timsTOF offset**
  (`build/evaluation_runs/<ds>/up_to_3_spectra/formula/record.json`: `ppm 10.0`, adducts "no calibration"). The
  champion profile ships 15 ppm plus a 1.45 ppm timsTOF offset. The pool, the frozen baseline and the old record all
  use the same 10 ppm window, so the comparison is like for like; a 15 ppm pool would be a different input.

## Hypothesis (Deep Research Idea #15)

Unified Reach v2 (`wave_d_s4_t1a_reach_v2`) is the shipped Track 2 stage. Its old LAO record read `np_annotated`
Net@25% `+0.0236 [+0.0219, +0.0254]`, on a pool other than the shipped one (see the end of this page). Four changes
may add to it:

- **(a) Un-alias the sources in the specialist.** Feature schema v1 counts a glyco parent or an MMP parent edit as a
  `has_vnp1` candidate, and a glyco core or an MMP seed edit as a `has_regio` candidate. Schema v2 gives each source
  its own indicator and adds four features that may only raise the probability (monotone +1):
  `log1p_mmp_count`, `sp_minus_rank2k`, `sp_minus_rank3k`, `flare2_vs_pool_second`.
- **(b) One Stage-1 budget across sources.** Replace the per-source caps (10 / 6 / 10) with one cross-source
  `FLARE v2 + ens4` ranking and a total cap of 24 per molecule, so a molecule with few grounded parents fills its
  budget with regio swaps, and the reverse.
- **(c) Tiered placement.** Today a generated candidate may enter at place 4 at the earliest. A confident one may take
  place 3 (`P_spec >= tier3_prob`), and a very confident one place 2 (`P_spec >= tier2_prob` and
  `sp_plus_f > known_sp[place 2] + tier2_margin`). Place 1 is never opened, library hits keep their places, the prior
  of a generated candidate stays 0, `kmax <= 2`, and every weight on positive evidence stays `>= 0`.
- **(d) Hardening.** Export the specialist's gradient-boosted trees to plain JSON and evaluate them with NumPy, so
  Kaggle (scikit-learn 1.6.1) never unpickles a model fitted under scikit-learn 1.9.1.

## What Phase 1 built

| Part | Where | What it does |
|---|---|---|
| (a) | [`local_isomer_reranker.py`](../../isomer_rank/local_isomer_reranker.py) | `FEATURE_SCHEMA_V2` (50 features: the 42 of v1 in place, `has_vnp1` / `has_regio` un-aliased, 8 appended); `extract_pool_features(..., schema=)`; `known_rank_context`; every model class takes `feature_schema`; a saved model records its schema (files without one are v1). |
| (a) | [`deep_reach_stage.py`](../../isomer_rank/deep_reach_stage.py) | `merge_reach_v2_sources` carries `mmp_count` and `ms2_support` (v1 reads neither); the live specialist path uses the loaded model's own schema. |
| (b) | [`deep_reach_wide.py`](../../isomer_rank/deep_reach_wide.py) | `WideStage1Config.unified_total_cap` (1 to 32, off by default), `score_unified_pool_for_mol`, `select_unified_verified_for_mol`, `_prefilter_unified_tail`. The per-source path is unchanged when the option is off. |
| (c) | `local_isomer_reranker.py` | `SpecialistAdmissionPolicy.tier3_prob / tier3_margin / tier2_prob / tier2_margin`; with all of them off, `admit_specialist_candidates` runs the legacy code unchanged. The tiered path never reorders known candidates, never opens place 1, and never places a generated candidate above a library-promoted known. |
| (d) | `local_isomer_reranker.py` | `export_hgbr_to_dict`, `NumpyHGBClassifier`, `export_specialist_dir_to_json`; `save_production_specialist` writes `monotone_hgbr.json` and checks parity; `load_production_specialist` prefers the JSON (refused if its SHA-256 differs from the record) and falls back to joblib only when there is no JSON. |
| pool | [`build_reach_pool.py`](build_reach_pool.py) | Rebuilds every Stage-1 pool on CPU and writes the Colab plan. |
| Phase 2 | [`run_phase2_eval.py`](run_phase2_eval.py) | Ingests the scores, reproduces Reach v2, refits, chooses the tiers, runs the judge. Ran on the real scores in 3,582 s. |
| Phase 2 | [`phase2_place_counts.py`](phase2_place_counts.py), [`judge_logged.py`](judge_logged.py) | Count the generated candidates per place in the judged lists; judge the deciding variants again with the swarm ledger on. |
| ship | [`fit_production_live.py`](fit_production_live.py) | Fits the specialist that the kept change ships ([record](fit_production_live.json)). |
| wiring | `config.py`, `deploy/notebook.py`, `deploy/kaggle_upload.py`, `deep_reach_stage.py`, [the new profile](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v3.json) | The four tier options, the profile, the packaging of `monotone_hgbr.json`; part (b) removed from the live stage. |
| wiring | [`profile_parity_main.py`](profile_parity_main.py), [`live_wiring_check.py`](live_wiring_check.py), [`shipped_policy_reading.py`](shipped_policy_reading.py) | Every profile against `main`; the live stage with the new profile; the shipped policy on the out-of-fold specialists (information only). |
| export | [`export_specialist_json.py`](export_specialist_json.py) | Exports the frozen production specialist to NumPy JSON ([record](export_specialist_json.json)). |

### The JSON tree export matches scikit-learn exactly

The frozen production specialist's 150 trees, exported to `monotone_hgbr.json`, give probabilities identical to the
joblib model on 50,000 random rows around its training distribution: max |difference| = `0.0`
([export_specialist_json.json](export_specialist_json.json)). The unit tests check the same at `1e-12` on rows with
missing values, and on a v2 model saved and loaded both ways.

## Tests

- [`pipeline/tests/test_reach_v3_placement.py`](../../tests/test_reach_v3_placement.py): 19 tests, all pass. They
  check that schema v1 features and the legacy admission are bit-exact against `main` (300 random trials), that the
  tiered placement never opens place 1, never reorders knowns, respects `kmax` and protects library hits, that the v2
  monotone weights are `>= 0`, that the NumPy trees match scikit-learn at `1e-12` (missing values included), that the
  loader refuses a JSON whose SHA-256 differs from the record, and the unified Stage-1 selection, floor and dedup.
- [`pipeline/tests/test_reach_v3_phase2.py`](../../tests/test_reach_v3_phase2.py): 14 tests, all pass. The inner
  OOF models behind fold f's choice never saw fold f (a stub specialist reports the folds it was trained on); the old
  selection on ordinary OOF probabilities is refused by the leak check; ingest refuses a wrong profile, a missing
  scorer, a candidates file that is not in the plan or whose SHA-256 differs from the record, a shard that scored other
  pairs than its file, mixed checkpoints, and any pooled pair without a score; `run` refuses the smoke-test cache.
- [`pipeline/tests/test_reach_v3_wire.py`](../../tests/test_reach_v3_wire.py): 19 tests. Every existing profile resolves
  the four tier options to `None` and builds a policy with no tier (local and Kaggle mode); the new profile differs
  from Reach v2 in exactly the five values and round-trips through the notebook; `validate` refuses the bad
  combinations; `deep_reach_unified_total_cap` is no option and the live stage does not read it; the shipped
  specialist's NumPy trees give the joblib copy's probabilities (max difference `<= 1e-12` on 20,000 rows) and its
  saved policy equals the policy the live stage builds from the profile; the Kaggle bundle and the notebook's flat
  fallback carry `monotone_hgbr.json` only when present; and the shipped policy at its edges (admission at `0.16`,
  place 3 at `0.70`, place 2 at `0.90` only when `sp_plus_f > known + 1.5`, the known wins ties, never place 1, at most
  2 generated candidates, library hits keep their places).
- [`profile_parity_main.py`](profile_parity_main.py) ([record](profile_parity_main.json)): all 14 profiles of `main`
  resolve to the same options on this branch, in local mode (113 options each) and in Kaggle mode, with the four tier
  options `None`.
- `scripts/run_tests.sh full` (3 workers) on the wired code (`db025b85`; later commits change only files in this folder): **1,089 passed, 11 skipped**, 312 s; `pipeline/tests/test_repo_invariants.py`: 7 passed. A first run on `1e877b22` failed one test, `config.py` over 1,000 lines, which `db025b85` fixed.
- Earlier: `scripts/run_tests.sh full` (3 workers, the box is loaded): **1,070 passed, 11 skipped**, 234 s, after Phase 2 (the
  code of `99af7c8a` plus the Phase 2 record scripts, which are not under test); 1,070 passed, 11 skipped on `99af7c8a`
  (the fixes of the pre-run review); 1,056 passed, 11 skipped on `991469ee`.
- Phase 2 dry run on **synthetic** scores (Enveda, TIMS Bench, Public NP; judge skipped): it ran end to end and wrote
  the selection and report files under `build/track2_reach_v3_placement/smoke/`. It only checks that the code runs:
  its numbers mean nothing and are quoted nowhere. The synthetic cache (`build/track2_reach_v3_placement/smoke_cache/`)
  never goes to `main`, and `run` refuses it outside `--smoke`.

## Stage-1 pools (rebuilt on CPU)

[`build_reach_pool.py`](build_reach_pool.py) `stage1` rebuilt every pool for the four dev04 datasets, both library
modes (noref, twins) and both conditions (A: answer present; B: answer deleted from the index), with the generator
settings of the records. It took 2,466 s (Enveda, 2 processes), 9,441 s (Public NP, 4 processes) and
14,544 s (GNPS, 6 processes), under `nice -n 10`.

**The Stage-1 runs used the reviewed code** (the pre-run reviewer's condition 5). All four runs started at 16:34 to
16:37 (local time), before the first commit of the branch (`67ac8db4`, 16:44) and before the reviewed commit
`991469ee`. [`stage1_code_provenance.py`](stage1_code_provenance.py) ([record](stage1_code_provenance.json)) shows:
`deep_reach_wide.py` has the same SHA-256 at `67ac8db4`, at `991469ee` and on disk, and was last written at 16:33:48,
before the runs; between `67ac8db4` and `991469ee`, `build_reach_pool.py` changed only `main` and `run_plan` and gained
the plan constants and `run_export_tables`, while `run_stage1` and every helper and setting it uses are identical;
Stage-1 imports neither `local_isomer_reranker.py` nor `deep_reach_stage.py`, the other two modules the branch
changes. The session's own log shows `build_reach_pool.py` written at 16:32:24 and next at 19:33, so the runs used the
`67ac8db4` text.

**The rebuild reproduces the record's pool.** The `wide` pool has exactly the record's unique pair counts on every
dataset: 306 (TIMS Bench), 4,101 (Enveda), 19,394 (Public NP) and 45,267 (GNPS),
the counts of [`track2_deep_reach_wide/colab_plan_dev04.json`](../track2_deep_reach_wide/colab_plan_dev04.json).

| Pool (gen file) | What it is |
|---|---|
| `wide` (`wide_gen_v1`) | `deep_reach_wide`, per-source caps 10 / 6 / 10 (the Reach v2 record) |
| `unified` (`unified24_gen_v1`) | (b): one cross-source FLARE v2 + ens4 budget of 24 |
| `mmp` (`mmp_gen_v1`) | MMP edits at the record's settings (parity) |
| `mmp_live` (`mmp_live_gen_v1`) | MMP edits at the live settings of `deep_reach_stage.py` |
| `glyco_live` (`glyco_live_gen_v1`) | glyco recombination at the live settings |

**Condition B Stage-1 recall** (the deleted answer is in the pool), `np_0_4`, noref, 1,029 molecules with an answer
([stage1_recall_np04.json](stage1_recall_np04.json)):

| Pool | Recall | Candidates per molecule | Enveda (168) | TIMS Bench (17) |
|---|---:|---:|---:|---:|
| `wide` (per-source caps) | 62.59% | 17.94 | 76.79% | 13 |
| unified, budget 20 | 61.61% | 19.55 | 77.38% | 12 |
| unified, budget 24 (`unified`) | 63.65% | 23.39 | 79.76% | 12 |
| unified, budget 24, 2 per source kept | 64.33% | 23.40 | 80.36% | 12 |
| unified, budget 28 | 65.50% | 27.20 | 81.55% | 13 |
| unified, budget 32 | 66.47% | 30.92 | 81.55% | 13 |
| record pool (`wide` + `mmp`) | 64.43% | 19.47 | 78.57% | 13 |
| live pool (`wide` + `glyco_live` + `mmp_live`) | 65.99% | 24.53 | 80.36% | 13 |
| v3 pool (`unified` + `glyco_live` + `mmp_live`) | 67.74% | 29.96 | 83.93% | 12 |

What this says about (b): **at a matched budget the single cross-source budget is not more efficient than the
per-source caps** (budget 20: 61.61% at 19.55 candidates, against 62.59% at 17.94 for `wide`). Its recall gain comes
from scoring more candidates. Keeping at least 2 per source adds 7 molecules at the same budget, so source diversity
matters. The v3 pool stays inside the 32-candidate Stage-2 limit (29.96 per molecule).

## The score cache: layout for the read-only install

Everything sits in this worktree's `build/track2_reach_v2/`, laid out so the integrator can install the folder
`score_cache/` read-only as the main checkout's `build/track2_reach_v2/score_cache/`. `run_phase2_eval.py` takes
`--cache-dir`, so it reads either copy.

| File in `score_cache/` | Content |
|---|---|
| `{ds}_{mode}_{pool}_gen_v1.json` (and `unified24_gen_v1`) | Stage-1 candidates: `{"mA": {molecule_id: [row, ...]}, "mB": {...}}`. `mA` is Condition A, `mB` Condition B. A row holds `key` (14-character InChIKey block), `smiles`, `formula_key`, the source flags and source fields (`parent_modcos`, `parent_n_matched`, `n_routes`, `min_seed_rank`, `best_parent_key`, `best_reaction`, `regio_subfamily`, `mmp_count`, `mmp_type`, `ms2_support`, `stage1_pf_score`, ...). `ds` is one of the four dev04 datasets, `mode` is `noref` or `twins`. |
| `{ds}_stage2_scores.parquet` (written by `run_phase2_eval.py ingest`) | One row per unique `(molecule_id, key)` of all pools of the dataset, both modes and both conditions. Columns: `molecule_id` (str), `key` (str), `smiles` (str), `cos_A_ema`, `cos_B_ema`, `cos_sim67`, `cos_final30B` (float64; raw cosines of the four ens4 checkpoints), `flare_v1`, `flare_v2` (float64), `glacier_v2` (float64; NaN where GLACIER has no query), `iceberg_bf` (float64; the ICEBERG backfill score). Ingest requires `glacier_v2` or `iceberg_bf` to be finite on every row. The batch scorer's names `glacier_v2_hybrid`, `flare_v1_score`, `flare_v2_score`, `iceberg_hybrid` are renamed to these, the same as the Reach v2 record. |
| `score_cache_manifest.json` | Per dataset: path, rows, bytes, SHA-256; the shard records (scores SHA-256, device, timing). |

`build/track2_reach_v2/stage1/` is kept for audit and is not needed by Phase 2 (`stage1` does not reload it): the raw Stage-1 rows
(`{ds}_{mode}_raw.parquet`), the ens4 and FLARE v2 Stage-1 screens (`{ds}_stage1_ens4.parquet`,
`{ds}_stage1_flare2.parquet`), the exact-key cache (`{ds}_exact_keys.parquet`), the Condition B budget sweep
(`{ds}_noref_unified_sweep_mB.json`) and timings (`{ds}_stage1_stats.json`).

**Reading a pool without this code.** `build_reach_pool.py export-tables` writes each composition flat, in
`score_cache/pools/{ds}_{mode}_{composition}.parquet` (`composition` = `record`, `live`, `v3`), merged exactly as the
live stage merges the sources (`deep_reach_stage.merge_reach_v2_sources`). One row per `(molecule_id, condition, key)`;
`condition` is `"A"` (answer present) or `"B"` (answer deleted from the index). Columns: `molecule_id`, `condition`,
`key`, `smiles`, `formula_key` (uint64, as in the frozen baseline lists), `sources` (comma-joined), `has_vnp1`,
`has_vnp2`, `has_regio`, `has_glyco_parent`, `has_glyco_core`, `has_mmp_parent`, `has_mmp_seed`, `parent_modcos`,
`parent_n_matched`, `n_routes`, `min_seed_rank`, `mmp_count`, `ms2_support`, `regio_subfamily`, `best_parent_key`,
`best_reaction`. `pools/pools_manifest.json` lists rows, molecules, bytes and SHA-256 per file. To get a pool's
Stage-2 scores, join a table to `{ds}_stage2_scores.parquet` on `(molecule_id, key)`. The baseline lists the pools
are placed into are the frozen `wave_d_s4_t1a` snapshots (`frozen_baselines.resolve_baseline_dirs`); for Condition B,
drop the answer keys from them first.

## The Colab plan (for the coordinator)

Only the coordinator allocates the GPUs, after the reviewer's pre-run `PASS` (given on commit `991469ee`).
`build_reach_pool.py plan` (0 CU) writes the union of all pairs of all five pools, both modes and both conditions, cut
into 4 shards balanced by molecule, each with its own `candidates.parquet`, `spectra.parquet` and `plan.json`, under
`build/track2_reach_v2/colab_plan/`. `plan_summary.json` there holds each shard's exact command (`coordinator_cmd`).

**The plan was written before the GNPS twins pass ended** (the coordinator's request, so the GPU need not wait).
[`plan_partial.py`](plan_partial.py) runs the reviewed `run_plan` unchanged, reading the three GNPS twins pool files
that did not exist yet (`mmp`, `mmp_live`, `glyco_live`) as empty; `plan_summary.json` lists them under
`pending_pool_files`. The plan holds 145,344 pairs (Enveda 7,896, TIMS Bench 605, Public NP 38,825, GNPS 98,018) in 4
shards of 36,336. [`topup.py`](topup.py) `audit` then counts the pooled pairs that no shard holds, and `prepare` writes
them as one more input (`colab_plan/topup/`) scored on CPU with `colab_batch_score.py --mode local`, the same profile,
the same checkpoint files, `--no-local-stores`, and 6 processes. Ingest takes the four shard outputs and the top-up
output together and fails if any pooled pair has no score. When the GNPS twins pass ended (14,544 s in all), the pools
held 145,377 pairs: **33 pairs were missing from the shards** (all GNPS twins, 20 molecules). They were scored on CPU in
59 s: 33 rows, 0 failures, every ens4, FLARE and GLACIER channel finite, the same nine checkpoint files (SHA-256) as
the plan uploads ([`topup_audit.json`](topup_audit.json); `colab_plan/topup/topup_plan.json`, `topup/out/`).

| Setting | Value |
|---|---|
| Scorer | `pipeline/isomer_rank/colab_batch_score.py --mode colab`, profile `wave_d_s4_t1a`, scorers `ens4,glacier_v2,flare_v1,flare_v2,iceberg`, TF32 off |
| Sessions | `reach-v3-pool-0` to `reach-v3-pool-3`, one after another (one GPU session was free) |
| GPU | `L4`, fallback `T4` only (no `A100`: it would cost up to 10 CU a shard) |
| Time limit | `--timeout-seconds 3000` per shard (under the 3,300 s hard cap) |
| Budget guard | `--max-cu-budget 8.0` per shard; the client also refuses to start under 1,000 CU left |
| Pairs | 145,344 unique `(molecule, key)` pairs in the shards, 36,336 a shard; the rest of GNPS twins in the CPU top-up |
| Upload | about 2.67 GB a shard: the code, the shard's inputs and the checkpoints. No GLACIER or ICEBERG store is uploaded: the remote scorer runs with `--no-local-stores` |
| Expected | about 20 to 30 min a shard; **about 3 to 4 CU in all**. Basis: the Reach v2 record scored 57,184 pairs on 2 T4 shards in about 20 min (about 1,430 pairs a minute a shard, 0.92 CU) |
| Worst case | about **10.9 CU on L4 for the four shards** (the reviewer's count): each shard's 3,000 s limit, plus the upload, the VM set-up and the 180 s grace of the polling loop, at 2.33 CU/h. `7.8 CU` (4 x 3,000 s alone) was an undercount |

The command for shard `s` (the final paths are in `plan_summary.json`):

```bash
.venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py --mode colab \
  --candidates build/track2_reach_v2/colab_plan/shard_<s>/candidates.parquet \
  --spectra build/track2_reach_v2/colab_plan/shard_<s>/spectra.parquet \
  --out build/track2_reach_v2/colab_plan/shard_<s>/out --profile wave_d_s4_t1a \
  --session reach-v3-pool-<s> --gpu L4 --fallback-gpu T4 --timeout-seconds 3000 --max-cu-budget 8.0
```

(paths relative to this worktree). Then, on CPU:

```bash
.venv/bin/python -I pipeline/results/track2_reach_v3_placement/topup.py audit
.venv/bin/python -I pipeline/results/track2_reach_v3_placement/topup.py prepare   # prints the CPU command; run it
.venv/bin/python -I pipeline/results/track2_reach_v3_placement/run_phase2_eval.py ingest \
  --shard-out build/track2_reach_v2/colab_plan/shard_0/out ... build/track2_reach_v2/colab_plan/shard_3/out \
              build/track2_reach_v2/colab_plan/topup/out
.venv/bin/python -I pipeline/results/track2_reach_v3_placement/run_phase2_eval.py run
```

**One score per 14-character key.** A pool can hold one key with two SMILES (tautomers or other spellings of one
structure; the reviewer counted 234 such pairs in the plan). The plan, the top-up and ingest keep one Stage-2 score
per `(molecule_id, key)`: the one of the SMILES first seen in dataset, mode (noref, twins), pool (`wide`, `unified`,
`mmp`, `mmp_live`, `glyco_live`) and condition (A, B) order. Every pool that holds the key uses that score. With all
pools final, **237 pairs** have two or three SMILES (Enveda 26, TIMS Bench 1, Public NP 68, GNPS 142; 0.16% of the
145,377 pairs) ([`topup_audit.json`](topup_audit.json)).

## Phase 2 method (fixed before any score exists)

[`run_phase2_eval.py`](run_phase2_eval.py) does all of Phase 2 on CPU. It reads no CASMI file and fits and chooses on
folds 0 to 4 only.

1. **Ingest.** `ingest --shard-out <shard>/out ...` fails closed unless, for every shard and the top-up: the scores
   match the SHA-256 in `scores.record.json`; TF32 was off; the record names the profile `wave_d_s4_t1a` and all five
   scorers; the candidates file beside the output is a file of the plan (`plan_summary.json` or
   `topup/topup_plan.json`) and its SHA-256 equals the record's `inputs.candidates_sha256`; the scored pairs are
   exactly the pairs of that file; and every shard used the same checkpoints (SHA-256). Then every pooled pair must
   have a score, the ens4 and FLARE channels must be finite, and every row must have GLACIER or ICEBERG. It writes
   `{ds}_stage2_scores.parquet` and `score_cache_manifest.json` (with the checkpoints' SHA-256). `run` refuses the
   synthetic smoke-test cache, refuses score files whose SHA-256 differs from that manifest, and names each score file
   with its SHA-256 in `phase2_report.json` (`score_inputs`).
2. **Parity.** The Reach v2 record's own procedure on the rebuilt `record` pool: `wide` + `mmp` (record settings),
   schema v1, 5-fold out-of-fold (OOF) refit (train on Condition B of the other folds, NP weight 2.0,
   `random_state = 42 + fold`), `REACH_V2_POLICY`, `judge.py lao` in noref and twins with the frozen baseline as
   `--base-a-dir`. Target: `np_annotated` Net@25% about `+0.0236`. This only checks the rebuild.
3. **The baseline, and the variants.** OOF probabilities for five (pool, schema) pairs: `record/v1` (parity),
   **`live/v1` (Reach v2 as shipped: `wide` + `glyco_live` + `mmp_live` with the shipped placement; this is
   `live_v1_reachv2`, the baseline of every decision)**, `live/v2`, `v3/v1` (`unified24` + `glyco_live` + `mmp_live`)
   and `v3/v2`. Each pair is placed with `REACH_V2_POLICY`, which separates the effect of (a) and of (b). The frozen
   production specialist on `live` (`live_v1_frozen_reachv2`) is read too, for information only (in-sample on dev04).
4. **Tiers, chosen by nested leave-one-fold-out.** For each held-out fold f, the thresholds are chosen on the other
   four folds (noref) and applied to fold f; the 32 molecules of the `external_check` fold use the choice made on all
   five folds. Stage 1 chooses the admission threshold (0.08 / 0.12 / 0.16), `tier3_prob` (off, 0.50 to 0.90) and
   `tier3_margin` (slot margin, 1.5, 2.0, 2.5). Stage 2 then chooses `tier2_prob` (0.85 / 0.90 / 0.95) and
   `tier2_margin` (1.5 to 4.0) on top of the stage-1 choice. A policy is chosen only if it raises `np_annotated`
   Net@25% on the selection folds and keeps, on those folds: no place-1 loss; `dev_pubchem_only` Condition A change
   `>= -0.004`; `np_0_4` Condition A change `>= -0.0004` (the judge's `dirs` DROP line is `-0.0005`); Enveda and
   PubChem-only Condition A change `>= -0.004`; and Enveda Net@25% no lower than the same probabilities under the
   Reach v2 placement. Ties go to the simpler policy. **No model behind fold f's choice saw fold f** (the pre-run
   reviewer's condition 1): an inner OOF loop fits, for each held-out fold f and each other fold g, a specialist on the
   three folds that are neither f nor g and scores fold g with it (20 extra fits per pool and schema,
   `run_inner_oof`); fold f's thresholds are chosen on these probabilities only, and `assert_no_selection_leak` stops
   the run otherwise. Fold f itself is then placed with its ordinary OOF probabilities (a model trained on the other
   four folds). The `external_check` fold uses the choice made on folds 0 to 4 with the ordinary OOF probabilities; no
   model or choice ever sees it. `placement_selection.json` records, per fold, the training folds of every inner model
   (`inner_train_folds`).
5. **Judge.** Ranked dirs for every variant, `judge.py lao` (noref, twins, `--out-json`), and `judge.py dirs` on
   Condition A for the baseline, the parity run and every tiered variant. Paired bootstrap (10,000 resamples, seed
   2026) of every variant against the baseline `live_v1_reachv2` and against the parity run, and of each tiered
   variant against the same pool and schema under the Reach v2 placement. **The place-2 tier is shown on its own:**
   every nested selection keeps two policies per fold, the one without the place-2 tier (`stage1`, variant
   `*_nested_t3`) and the final one (`final`, variant `*_nested_t3t2`); both are judged (`lao` and `dirs`), and the
   place-2 step is tested by itself (`*_nested_t3t2__vs__*_nested_t3`). Reach v2 admits at place 4 or lower, so place 2
   is a new risk. Slices include `np_cho` (the judge's own mask).
6. **Gate.** Stop on any place-1 loss, on `dev_pubchem_only` harm below `-0.005`, or on more than 2 generated
   candidates in the top 25 on average. KEEP needs LAO `KEEP` in noref and twins and no `DROP` from `dirs`; to replace
   Reach v2 it must also beat the baseline `live_v1_reachv2` (same rebuilt pool, shipped placement) on `np_annotated`
   Net@25% with a paired 95% interval above zero and must not lower `enveda_0_4` Net@25%. The old `+0.0236` is not a
   gate. The place-2 tier is locked only if its own step passes all of these.

## Files outside git

**What `main` reads after the merge.** The new profile `wave_d_s4_t1a_v2_t1c_reach_v3` reads one folder that is not
on `main` yet: `build/track2_reach_v3_placement/production_specialist_live_tiered/`. Install it read-only in the main
checkout's `build/` at the same path. Every other file the profile reads is already on `main` (the profile of Reach v2
plus this folder).

| Path (under the main checkout's `build/`) | Bytes | SHA-256 |
|---|---:|---|
| `track2_reach_v3_placement/production_specialist_live_tiered/monotone_hgbr.json` | 120,427 | `e225f3e0c3beb8f7064e47a4f2f3672101e2bd85d1c0fd73b899ee468d347b3c` |
| `track2_reach_v3_placement/production_specialist_live_tiered/monotone_logistic.json` | 5,563 | `c4be2145898bfc4a9d94ce0f80a1740407b6b20684b3625f829107d24cf36688` |
| `track2_reach_v3_placement/production_specialist_live_tiered/specialist.record.json` | 4,960 | `38cefe02210b731da1b27b48a4fb7f28df649fc2a98e20f7a4d514db6735dd6c` |
| `track2_reach_v3_placement/production_specialist_live_tiered/monotone_hgbr.joblib` | 84,482 | `da46056231be4813ed65cccc104fa7c3af0a11875e0ede79b425f87269475cd3` |

The loader reads `monotone_hgbr.json` (its SHA-256 is checked against the record) and never unpickles the joblib copy;
the joblib copy stays because the Kaggle bundle still requires it and the parity test reads it. The source is this worktree's
`build/track2_reach_v3_placement/production_specialist_live_tiered/` ([`fit_production_live.json`](fit_production_live.json)).

**What the next experiments read.** `build/track2_reach_v2/score_cache/` is already installed in the main checkout
(its `INSTALLED.json`, 70 files, 487,984,945 bytes, from commit `6cf292aa`). Nothing in it has changed since.

**The full manifest.** [`write_files_manifest.py`](write_files_manifest.py) wrote the manifest of every file of this
experiment in `build/track2_reach_v2/` (path, size, SHA-256), copied here as [`files_manifest.json`](files_manifest.json):
129 files, 889,834,743 bytes, SHA-256 `2a351db11bf0fcee63678ea095f8fbd2909293fcd20e6655c07bbe614d88e0f0` (commit
`6cf292aa`). The files written after it have new names.

| Path (this worktree's `build/`) | What | Needed by |
|---|---|---|
| `track2_reach_v2/score_cache/` | Stage-1 pools and Stage-2 scores (installed on `main`) | the next Track 2 experiments |
| `track2_reach_v2/stage1/`, `track2_reach_v2/colab_plan/` | Stage-1 audit files; the Colab shards | nothing (audit) |
| `track2_reach_v3_placement/production_specialist_live_tiered/` | the kept specialist | `main` (the new profile) |
| `track2_reach_v3_placement/variants/`, `base_a/` | the judged Phase 2 lists (175 MB and 52 MB) | the pre-merge review only; `run_phase2_eval.py run` writes them again |
| `track2_reach_v3_placement/live/`, `live_final_code/` | the live runs of the wiring check | the pre-merge review only |
| `track2_reach_v3_placement/production_specialist_json/` | the frozen Reach v2 specialist as NumPy JSON | nothing (part (d) check) |

## The options (declared in `pipeline/config.py` on this branch)

| Option | Type, default | Meaning |
|---|---|---|
| `deep_reach_specialist_tier3_prob` | `float` or `None`, `None` | specialist probability for a generated candidate at place 3. |
| `deep_reach_specialist_tier3_margin` | `float` or `None`, `None` | margin over the place-3 known when larger than the candidate's slot margin; `None` means the slot margin. |
| `deep_reach_specialist_tier2_prob` | `float` or `None`, `None` | specialist probability for place 2; must be `>= tier3_prob`. |
| `deep_reach_specialist_tier2_margin` | `float` or `None`, `None` | margin over the place-2 known; `None` means the policy's `2.0`; needs `tier2_prob`. |

All four default to `None`, so no existing profile changes. `PipelineConfig.validate` refuses them without
`deep_reach`, without `deep_reach_specialist_dir`, a margin without its probability, and `tier2_prob < tier3_prob`.
Each has a notebook constant (`DEEP_REACH_SPECIALIST_TIER3_PROB`, ...). `config.py` must stay under 1,000 lines (a test); to make room, `parse_set_override` and `parse_set_overrides` were written shorter with the same behaviour (the option lookup and the dict of overrides). `deep_reach_unified_total_cap` (part (b)) is
**not** declared: part (b) was not kept, and the live stage no longer reads it (`deep_reach_stage.py` builds
`WideStage1Config` with the per-source caps only, as on `main`). The unified selection stays in `deep_reach_wide.py`
for the record's scripts (`build_reach_pool.py`) and cannot be reached from a profile or `--set`. Part (a) (feature
schema v2) has no option: the live stage uses the schema saved with the specialist, and both shipped specialists are
schema v1.

**The new profile** [`wave_d_s4_t1a_v2_t1c_reach_v3`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v3.json) is
`wave_d_s4_t1a_v2_t1c_reach_v2` with five values changed: `deep_reach_specialist_dir` =
`$INPUTS/track2_reach_v3_placement/production_specialist_live_tiered`, `deep_reach_specialist_prob_threshold` = `0.16`,
`deep_reach_specialist_tier3_prob` = `0.70`, `deep_reach_specialist_tier2_prob` = `0.90`,
`deep_reach_specialist_tier2_margin` = `1.5`. The live stage builds its policy from these options
(`_specialist_tier_kwargs`); it equals the policy saved with the specialist (a test checks it).

**Packaging for Kaggle** (no dataset or notebook was built or uploaded). `kaggle_upload.py` bundles
`monotone_hgbr.json` beside the three specialist files when the folder has it (`specialist_bundle_files`); a folder
without it (the Reach v2 specialist) bundles the three files as before. The notebook's flat fallback in `config.py`
(`notebook_stack_options`) copies `monotone_hgbr.json` when the dataset has it and goes on without it otherwise.

## Documents that disagree with the live code

1. **The Reach v2 LAO record is not the pipeline that ships.** [`track2_reach_v2_wire/README.md`](../track2_reach_v2_wire/README.md)
   reports `+0.0236` for the wired Reach v2, but its LAO run used the `wide` pool plus MMP edits at the record's
   settings (6 parents at modified cosine `>= 0.60` over the 120 most common deltas, 3 parent edits x 8 products, and
   24 seed edits x 12 products of which an ens4 filter keeps at most 2 per molecule), no glyco candidates, and a 5-fold OOF refit of the specialist. The live profile
   `wave_d_s4_t1a_reach_v2` also runs `glyco_recomb`, runs MMP with other settings (12 parents at `>= 0.50`, 4 parent
   edits x 8, 4 seed edits x 12), and scores with the frozen production specialist. Phase 2 measures both pools
   (`record` and `live`) and judges against `live`. The record's MMP cache came from
   [`track2_mmp_edit/run_dev04_eval.py`](../track2_mmp_edit/run_dev04_eval.py), which calls the ens4 seed filter
   with `max_keep_per_mol=2` (lines 572 and 573), so the record kept up to 2 seed edits per molecule, not 1. The
   rebuilt `mmp` pool uses the same call. Check of the rebuild: the record counts 5,562 MMP pairs that were not
   already in the `wide` pool (`track2_mmp_edit/summary.json`, `total_uncached_pairs_dev04`); the rebuilt pool has
   5,186 (Enveda 315, TIMS Bench 24, Public NP 1,469, GNPS 3,378): 376 fewer (6.8%). The `wide` pool matches the
   record exactly, so the MMP part of the `record` pool is close to the record's, not identical. The cause is not
   known (the record's count may also be taken against its score cache rather than its pool). The parity run of
   Phase 2 shows whether it matters; it is not the baseline of any decision.
2. **The frozen production specialist never saw glyco or MMP candidates.** Its record
   (`build/track2_deep_reach_wide/production_specialist/specialist.record.json`) says `train_mode:
   noref_mB_flare_10_6_10`: it was fitted on the `wide` pool alone. In production it scores glyco and MMP candidates
   through the schema-v1 aliases (`has_vnp1`, `has_regio`).
3. **Two default policies.** `DEFAULT_SPECIALIST_POLICY` in `local_isomer_reranker.py` uses thresholds `0.08` and a
   regio margin of `2.0`; the policy saved with the production specialist and the live defaults use `0.12` and `2.5`.
   The live stage builds its policy from the options, so the code default is not used live.

## Points the pre-run reviewer accepted as they stand (for the pre-merge reviewer)

1. **Condition A parent exclusion differs from the live stage.** The live stage (`deep_reach_stage.py`, near line
   1360) also excludes, as parents, every structure key whose reference spectrum the library mode hides for the
   molecule. The pool builder passes the hidden spectra (`hidden`), but in Condition A it excludes no parent keys (in
   Condition B it excludes the answer's keys). The reviewer saw no effect.
2. **The formula window is the evaluation runs' 10 ppm, no timsTOF offset**, not the champion's 15 ppm + 1.45 ppm
   (see "What the rebuilt cache holds" above). The pool, the frozen baseline and the old record share it.
3. **Ingest fails on any NaN** in the ens4 and FLARE channels, and on any row without GLACIER or ICEBERG.
4. **The JSON tree export runs on every save** of a specialist (`save_production_specialist`), with its parity check.
5. **The place-2 tier overrides `protect_top_m=2` by design**: when `tier2_prob` is set and met, a generated candidate
   may take place 2 (never place 1, never above a library-promoted known).
6. **The 32 `external_check` molecules** are scored with the mean of the five fold models and placed with the
   choice made on folds 0 to 4; they are never trained or tuned on.
