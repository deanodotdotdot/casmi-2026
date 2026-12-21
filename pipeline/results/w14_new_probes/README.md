# Wave 14 Two New Zero-Noise Leaderboard Probes (`zero-prior-rerank` & `preshortlist-rescues-only`)

- **Branch:** `exp-w14-new-probes`
- **Track:** `infra` (`verdict: INFRA`)
- **Compute & Data Locks:** `0 CU` (local CPU only), **`0` CASMI reads**, **`0` `sealed_1_3` reads** (strictly `dev_2_3` and `dev04` folds `0–4`), **0 Kaggle uploads or submissions**.
- **Default-OFF Guarantee:** Both probes are strictly opt-in (`shortlist_zero_prior_probe: bool = False`, `probe=None` default) with `0.0` bit-exact diff on normal runs.
- **Code & Tests:** [`pipeline/submission.py`](../../submission.py), [`pipeline/config.py`](../../config.py), [`pipeline/isomer_rank/stage.py`](../../isomer_rank/stage.py), [`pipeline/isomer_rank/shortlist.py`](../../isomer_rank/shortlist.py), [`pipeline/deploy/notebook.py`](../../deploy/notebook.py), [`pipeline/deploy/kaggle_upload.py`](../../deploy/kaggle_upload.py), [`pipeline/tests/test_w14_new_probes.py`](../../tests/test_w14_new_probes.py).
- **Calibration Artifacts:** [`calibrate_new_probes.py`](calibrate_new_probes.py), [`calibration_report.json`](calibration_report.json), [`summary.json`](summary.json).

---

## 1. Probe 1: `zero-prior-rerank` (Submission-Stage Only — Zero Extra Runtime)

### Behavior
- Registered in `PROBE_RERANK`, `NO_SEED_PROBES`, and `PROBES` in `pipeline/submission.py` with full constant parity in `pipeline/deploy/kaggle_upload.py`. Refuses `--shuffle-seed`.
- For each molecule in `ranked.parquet`: excludes generated rows (`~_row_is_generated`), computes exact `z_sp = score - prior` (`float64`, non-finite -> `-inf`), pins `promoted == True` rows first in emitted `rank` order, sorts all `!promoted` DB rows strictly by `(-z_sp, rank, key)`, deduplicates by `key`, takes top `25`, and pads any missing slots with distinct `< 90 Da` `PROBE_FILLERS`. Logs Rank-1 change count and promoted-retention count in `submission.attrs["probe_class_info"]`.

### Local `0-CU` Calibration (`boardsim_ac --split dev_2_3`, `20 x 400 = 8,000` obs)

| Profile | Weight Set | Baseline Full | `zero-prior-rerank` | `Δ` (`probe - base`) | Rank-1 Changed | Promoted R1 Kept |
|---|---|---:|---:|---:|---:|---:|
| **`0.492`** (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`) | `boardsim_ac` default | `0.4253` | `0.3842` | `-0.0410` | `41.6%` (`3,325/8,000`) | `20.9%` (`1,673/8,000`) |
| **`0.492`** | `M6` joint | `0.4894` | `0.4354` | `-0.0540` | `41.6%` | `20.9%` |
| **`0.492`** | `Sub #1`-updated (`w_C2B = 0.132`) | `0.4873` | `0.4404` | `-0.0469` | `41.6%` | `20.9%` |
| **`T33`** (`w14_fast_bundle`, live T08 `0.02/0.35`) | `boardsim_ac` default | `0.4264` | `0.3868` | `-0.0396` | `42.6%` (`3,410/8,000`) | `20.9%` (`1,673/8,000`) |
| **`T33`** | `M6` joint | `0.4907` | `0.4370` | `-0.0538` | `42.6%` | `20.9%` |
| **`T33`** | `Sub #1`-updated (`w_C2B = 0.132`) | `0.4885` | `0.4422` | `-0.0464` | `42.6%` | `20.9%` |

Per-stratum `zero-prior-rerank` breakdown on `dev_2_3` (`0.492` / `T33`):
- `Class1_twins`: `0.8954 -> 0.8151 (-0.0803)` / `0.8973 -> 0.8154 (-0.0820)`
- `Class2A_coconut`: `0.7580 -> 0.5779 (-0.1800)` / `0.7610 -> 0.5785 (-0.1825)`
- `Class2B_unannot`: **`0.3642 -> 0.4703 (+0.1061)`** / **`0.3637 -> 0.4823 (+0.1187)`**
- `Class3A_1hop` & `Class3B_cluster`: `0.0000` (generated rows excluded by design)

*Note on `T33` (`w14_fast_bundle`) coupling:* On `T33`, `W13-C1` uses `w13c1_cond_weight_mode="mol_top1_pubchem"` (`w_base=0.02`, `w_pub=0.35`), which chooses the per-molecule `W13-C1` weight based on whether the baseline prior-ordered Rank 1 is PubChem-only. Thus `z_sp = score - prior` on `T33` retains a minor second-order prior-conditioned spectral weight on molecules where `mol_top1_pubchem` triggered, whereas `0.492` (`subformula_ranker_weight=0.015`, uniform) has zero prior-conditioned spectral coupling.

### Pre-Registered Board Interpretation Bands (Probe 1, Contiguous; Board Noise `±0.03`)
- **`>= 0.480`** (within `-0.012` of `0.492` or higher; inside the `0.03` board noise band): proves frozen priors are over-weighted or neutral on the hidden test, unlocking conditional/softened prior re-calibration.
- **`0.440` to `< 0.480`** (centered on `~0.455–0.465`, spanning the `M9` / `Sub #1` predictions `0.440–0.465` within `±0.03` noise): matches `M9`, confirms frozen priors are net-positive on `Class 2A` and must not be globally weakened.
- **`< 0.440`** (`-0.052+` drop, clearly outside `0.03` noise): confirms `Class 2A` annotated NPs dominate unpromoted hits and priors must stay strong.

---

## 2. Probe 2: `preshortlist-rescues-only` (Stage-1/Stage-2 Opt-In + Disjoint Submission Filter)

### Behavior
- Opt-in `shortlist_zero_prior_probe: bool = False` in `pipeline/config.py` (`shortlist` category, `SHORTLIST_ZERO_PRIOR_PROBE` in `notebook.py`), automatically enabled whenever `--probe preshortlist-rescues-only` is passed to `submission.py` or `kaggle_upload.py`.
- Inside `pipeline/isomer_rank/stage.py` (`shortlist.apply_zero_prior_probe` / `finalize_zero_prior_probe_scores`): computes exact shipped `S_base` (`K=100`, `npflag_before_shortlist=True, npobt_before_shortlist=True`, full priors), writes `(molecule_id, key)` to `base_shortlist_keys.parquet` in `ranked_dir`, selects `S_zero_prior` (`K=100`) strictly by `a * formula_llr + b * ranker_cosine` (ZERO `prior`, ZERO `npflag`, ZERO `npobt`), disables `deep_reach` generation, `batch_delta_net`, and library promotion, and runs the Stage-2 neural stack **once** on full `K=100` `S_zero_prior`. Both `submission.run` and `kaggle_upload.py` refuse `shortlist_zero_prior_probe=True` unless `probe == "preshortlist-rescues-only"` (and `--variant` is set on `kaggle_upload.py`).
- Inside `pipeline/submission.py`: loads `ranked.parquet` + `base_shortlist_keys.parquet` (failing loudly with `FileNotFoundError` if missing), drops every `(molecule_id, key)` in `S_base` and all generated rows, ranks `R_new = S_zero_prior \ S_base` strictly by `(-(score - prior), rank, key)`, deduplicates by `key`, takes top `25`, pads with `< 90 Da` `PROBE_FILLERS`, logs `mean |R_new|` and count with `|R_new| > 0`, and asserts `len(output_keys ∩ S_base) == 0` on every molecule.

### Local `0-CU` Calibration (`dev04` Folds `0–4`, `0` CASMI, `0` `sealed_1_3`)

| Dev04 Slice | `n` | `W13-A2` Full-Index `S_base` Recall | `dev04_cube` Mean `\|R_new\|` | Rescued in `R_new` Top-25 | Probe 2 Stage-1 MRR@25 |
|---|---:|---:|---:|---:|---:|
| `enveda_0_4` | `168` | `100.00%` | `1.60` | `0` | `0.0000` |
| `np_0_4` | `1,029` | `98.15%` | `1.63` | `13` | `0.0083` |
| `dev_pubchem_only` | `501` | `92.81%` | `2.72` | `15` | `0.0221` |
| `pseudo_unannotated_np` *(answer prior `-4.50` nats)* | `1,029` | `85.71%` *(flags)* / `90.96%` *(pubonly)* | `2.09` | `58` | `0.0409` |

*Note on `dev04_cube` candidate truncation:* `dev04_cube` stores a compact candidate subset (median `103` candidates/mol, always retaining truth rows alongside `S_base`), so `mean |R_new|` inside `dev04_cube` (`1.6–2.7`) is much smaller than full-index `|R_new|` and the resulting Stage-1 rank-order MRR@25 on `dev04_cube` is an optimistic upper bound for the ranking step. The `w13a2_full_index_*` scenarios below anchor the recall rate to the full-index `W13-A2` audit (`step1_audit.json`).

Projected real-board Probe 2 scores across all 3 weight vectors:

| Scenario | `boardsim_ac` Default | `M6` Joint | `Sub #1`-Updated (`w_C2B = 0.132`) |
|---|---:|---:|---:|
| `w13a2_full_index_conservative_pubonly` | `0.0052` | `0.0034` | `0.0034` |
| `dev04_cube_direct_stage1` | `0.0100` | `0.0062` | `0.0066` |
| `w13a2_full_index_optimistic_mask_flags` | `0.0122` | `0.0075` | `0.0080` |
| `high_truncation_hypothetical_20pct_missing_in_db` | `0.0258` | `0.0153` | `0.0170` |

### Pre-Registered Board Interpretation Bands (Probe 2, Contiguous; Board Noise `±0.03`)
- **`>= 0.015`** on the real board: proves a meaningful share of the missing `38%` is in-DB structures killed by pre-shortlist priors -> immediately prioritizes `K=200` / stratified zero-prior + annotated-quota pre-shortlist upgrades.
- **`0.004` to `< 0.015`** (intermediate/inconclusive band, below the `0.03` single-submission noise floor): modest pre-shortlist rescue consistent with our `dev04_cube` / optimistic `W13-A2` projections (`0.0066–0.0080`), insufficient alone to justify heavy `K=200` runtime without targeted light-molecule gating.
- **`< 0.004`** (`0.000` to `< 0.004`): proves pre-shortlist truncation is negligible on the hidden test -> closes `K=200` / pre-shortlist rescue permanently and confirms the missing `38%` truly sits outside our 93M index.

---

## 3. Ready-to-Run Kaggle Commands (STOPPED — Requires Explicit User Approval)

Do **not** execute until merged to `main` and explicitly approved by the user:

```bash
# 1. Upload code dataset once for the probe variant (reuses existing static ranker dataset via --ranker-variant)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant w14-probe-zpr

# 2. Push Probe 1 (`zero-prior-rerank`) notebook on T33 (`w14_fast_bundle`) or `0.492`
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook \
  --profile w14_fast_bundle --probe zero-prior-rerank \
  --variant w14-probe-zpr --ranker-variant <EXISTING_RANKER_VARIANT> --gpu --commit-smoke-n 0

# 3. Push Probe 2 (`preshortlist-rescues-only`) notebook (automatically sets SHORTLIST_ZERO_PRIOR_PROBE=True)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant w14-probe-pslr
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook \
  --profile w14_fast_bundle --probe preshortlist-rescues-only \
  --variant w14-probe-pslr --ranker-variant <EXISTING_RANKER_VARIANT> --gpu --commit-smoke-n 0
```
