# Declarative Pipeline Profiles & Weight Sets

Declarative JSON profiles under `pipeline/profiles/` are loaded by `pipeline/config.py` using `--profile <name_or_path>` and repeatable `--set KEY=VALUE` overrides across `pipeline/isomer_rank/stage.py`, `pipeline/run.py`, `pipeline/submission.py`, and `pipeline/deploy/kaggle_upload.py`. Legacy per-option CLI flags are retired in favor of this single declarative interface.

## Usage examples

```bash
# Run the promoted 0.482 Wave D + S4 champion stack locally
.venv/bin/python -I pipeline/run.py --spectra <path> --out <dir> --spectra-state cleaned --profile wave_d_s4

# Run Wave D + S4 with ad-hoc typed overrides
.venv/bin/python -I pipeline/isomer_rank/stage.py --candidates <cand> --spectra <spec> --out <dir> \
    --profile wave_d_s4 --set fragment_rules_v2=false --set glacier_batch_size=32

# Disable e180 gating on top of wave_d_s4 (skips e180_exclude_keys lookup cleanly)
.venv/bin/python -I pipeline/isomer_rank/stage.py --candidates <cand> --spectra <spec> --out <dir> \
    --profile wave_d_s4 --set e180_library_policy=off

# Push a Kaggle notebook directly from the same profile tested locally
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --profile wave_d_s4 --gpu \
    --set glacier_batch_size=96
```

`--set KEY=VALUE` parses types strictly from `pipeline/config.py` `OPTION_SPECS`: `true`/`false`/`1`/`0` for booleans, integers, finite floats, `none`/`null` for `None`, strings/paths, and comma-separated or JSON lists for `path_list` options. Unknown keys, malformed expressions, invalid choices, or incompatible flag combinations fail fast.

## Shipped profiles

All 40 JSON profiles in `pipeline/profiles/` are covered by unit or regression tests and submission records (`pipeline/results/w17_repo_cleanup/profile_audit.json`). The main active and historical milestone profiles are:

| Profile | Status | Description |
|---|---|---|
| `w16_sub2_w1a_search` | `sub_59663882_pending` | Wave 16 Sub #2: `0.494` anchor + live `513k`-parent 2-hop + live `W1-A v2` 1-round `GLACIER v2 + W13-C1 h2` search + Track `O5` `r50` adaptive routing inside `C3Placer rank13_cal` (plus `w16_sub2_w1a_search_rank23` zero-Rank-1 variant). |
| `w16_sub1_c3_placer_twohop` | `co_best_0494` | Wave 16 Sub #1 (`0.494`, sub `59542674`): `w15_0492_anacross` + live condition-symmetric 2-hop + `C3Placer` `rank13_cal`. |
| `w15_0492_anacross` | `co_best_0494` | Wave 15 clean `0.492` + 2-seed `F7-AnaCross` (`0.494`, sub `59504538`, `flare_v1` intact, no `T08`/`T35`). |
| `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` | `prior_best_0492` | Wave 13 5-channel neural stack (`W13-C1` v2) + `#59v2` + `#22` (`0.492`, sub `59382872`, co-best with `reach_v4_shift_p59_fb` `59361080`). |
| `wave_d_s4_t1a` | `cube_baseline_0486` | Promoted `dev04_cube` evaluation baseline (`0.486`, sub `59224763`): `wave_d_s4` + Track 1A safer hard-promotion library rule. |
| `wave_d_s4` | `historical_0482` | Wave D + Track 1 locked zero-parameter `S4` forensic fixes (`0.482`, sub `59127707`). |
| `wave_d` | `historical_0476` | Wave D Primary (`0.476`, sub `59033168`): `ens4_AB_ema` + timsTOF `GLACIER v2` + `FLARE v1+v2` + `ICEBERG` backfill + variance-locked `combiner_v2`. |
| `legacy_0425` | `legacy_default` | Exact bare CLI legacy default (`_stage.json`, `0.425` public board): `ranker-mean-of-three-final30b` + release GLACIER + legacy library matcher, bit-exact unchanged. |
| `v3_template` | `template` | Declarative template for trained v3 stack configurations. |

## Asset paths & Kaggle `:DEST_NAME` basename convention

Symbolic asset roots (`$INPUTS/...`, `$ROOT/...`, `$OUT/...`) expand to real local paths via `pipeline/paths.py` during local execution. Under `kaggle_mode=True` (`kaggle_upload.py`), each symbolic path reduces strictly to its plain basename (for example, `$INPUTS/glacier/s3_arm3_v2.pt` -> `"s3_arm3_v2.pt"`, `$ROOT/pipeline/results/combiner_v2/combiner_v2.json` -> `"combiner_v2.json"`).

When staging assets into the Kaggle ranker dataset with `kaggle_upload.py prepare` or `ranker`, pass `PATH:DEST_NAME` whenever the staged filename must match the profile's basename instead of `kaggle_upload.py`'s generic default (`glacier_pos.pt`, `flare.pt`, `iceberg.pt`, etc.):

```bash
.venv/bin/python -I pipeline/deploy/kaggle_upload.py prepare --profile wave_d \
    --glacier-pos-file build/glacier/s3_arm3_v2.pt:s3_arm3_v2.pt \
    --glacier-neg-file build/glacier/s3_neg_v2.pt:s3_neg_v2.pt \
    --flare-file build/flare/flare_v1_last.pt:flare_v1_last.pt \
    --flare-v2-file build/flare/flare_v2_ema.pt:flare_v2_ema.pt \
    --iceberg-file build/iceberg/iceberg_timstof_inten_best.pt:iceberg_timstof_inten_best.pt \
    --spectral-combiner-v2-file pipeline/results/combiner_v2/combiner_v2.json:combiner_v2.json \
    --omit-legacy-glacier
```

## Active vs. historical weight sets (`pipeline/isomer_rank/weight_sets/`)

All 31 non-`_stage` JSON files in `pipeline/isomer_rank/weight_sets/` are preserved because every one is covered by unit/regression tests or historical submission records (and `test_write_weights_py_reproduces_the_shipped_files` asserts that `weight_sets/` contains only JSON files):

- **Active sets:**
  - `ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable` (extends `ranker-mean-of-four-ens4-ab-ema`): current best model (`wave_d`, `wave_d_s4`, `v3_template`).
  - `ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable` (extends `ranker-mean-of-three-final30b`): bare CLI default in `_stage.json` (`legacy_0425`, `0.425`).
  - `formula-only`: spectrum-free fallback & formula-only baseline (zero torch/RDKit dependency).
- **Historical & regression-test sets:** earlier single-checkpoint (`ranker`, `ranker-glacier` `0.392`, `ranker-fragments-analogues` `0.386`, `ranker-glacier-fragments-analogues` `0.409` and its ablations), mean-of-three (`0.420`, `0.421`, `0.424`, `0.461`, `0.473`), and opt-in Wave 2 ListNet (`wave2_listnet_v2clean`, `0.459`) sets referenced by `pipeline/CURRENT.md` and `pipeline/tests/`.
