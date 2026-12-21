# Multi-Polarity Champion Simulation Factory (`exp-sim-factory`)

This directory contains the scripts and record for **Experiment 2a (`exp-sim-factory`)**, which generated **`9,763,100` timsTOF simulated MS/MS spectra** (post-scrub; `9,771,316` initial) across **`814,289` leak-free neutral annotated non-library structures** and three canonical adducts (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`) to train `Ranker-v2` (`Exp 2`).

## Why These Three Datasets

- Previous experiments ([`pipeline/results/isomer_finetune/README.md`](../isomer_finetune/README.md)) showed that adding simulated PubChem-only isomers as training positives hurt the contrastive ranker by `-0.02` to `-0.06`.
- Earlier positive-only simulated rankers (`sim67`, `sim67_timstof`) had zero negative-mode simulations and degraded on negative adducts relative to `final30`.
- Here we simulate every valid neutral annotated non-library structure across three timsTOF adducts using the Wave 1 champion simulators (`s3_arm3` for `[M+H]+`, `s2_neg` for `[M-H]-` and `[M+CH2O2-H]-`), at `20`, `40`, and `60 eV` plus their Enveda base-peak-intensity-weighted merge (`0.507 / 0.331 / 0.162`, variant `sum`).

## Inputs, Checkpoints, and Leakage Hygiene

| Input | Path | SHA-256 |
|---|---|---|
| Raw neutral annotated structures (`815,631` rows) | `/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream/track2/structures_neutral.parquet` | — |
| Positive champion `s3_arm3` (`[M+H]+`, `losses=(H2O, 2H2O)`, `own_encoder=True`) | `/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt` | `ea88dc25c1d5c08dc8a814e16e979a7efea9cdc13cb46e58171b48c48aef3481` |
| Negative champion `s2_neg` (`[M-H]-` & `[M+CH2O2-H]-`, `losses=(H2O, 2H2O, CO2, CO)`, `own_encoder=True`) | `/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/stage2/s2_neg/best.pt` | `5f999cb4b020cb103d52f49b8f500f6e4af9543c386bf2dd26588091ca02daad` |

### Initial Preparation and Post-Review Scrub Remediation (`simulate_factory.py scrub`)

1. **Initial GPU run (`814,983` structures):** `prepare` dropped `522` raw-key matches against frozen alias lists, evaluation answers, and `combined.parquet` (`molecule_key`), plus `126` chemistry/CUDA guards (`125` `normalize_smiles` drops, `1` ferrocene with heavy-atom degree `>= 8`), keeping `1,060` zero-hydrogen structures for `[M+H]+` only (`813,923` structures for negative mode).
2. **Post-review audit & remediation (`694` additional structures removed + `3,800,806` negative `[M]-.` peaks clipped, `0 CU`):** Independent PR #16 review uncovered two boundary bugs in the initial run:
   - **Leakage & isotope hygiene (`C1`):** The initial `collect_exclusion_keys()` read raw `b1_*` IDs from `final_slice_t1.txt` instead of resolving them via `pipeline.evaluation.identity.load_protected()`, omitted `combined.parquet` `inchikey14`, `identity_registry.parquet`, and `placeholder_answers.parquet`, and did not tautomer-canonicalize candidate SMILES. That left `1` protected `final_slice_t1.txt` deuterated molecule (`VYMDGNCVAMGZFE` -> `PKYKNPLSFOKASK`, `b1_7d717b7d`), `1` unseen `CASMI 2022 transfer` tautomer (`OYUWHGGWLCJJNP` -> `QUEKASJPSCGWPY`, `ev-f6e675fa16d57cb3`), `56` other eval/excluded structures, `115` `combined.parquet` `inchikey14` overlaps, `382` remaining isotope-labeled structures, and `3` diatomics (`BrBr`, `[Se]=[Se]`, `II`).
   - **Negative `[M]-.` radical-anion peak (`M1`):** `s2_neg` masks intensities above `neg_full_cut = [M-H]- + 0.05 Da` during training, so mode-1 `[M]-.` (`[M-H]- + 1.0078 Da`) was unsupervised and passed through `clean_peaks` (`<= pmz + 2.0 Da`).
   - **Fix applied in code and on disk:** `simulate_factory.py` (`collect_exclusion_keys`, `_inspect_smiles_chunk`, `_clean_chunk_worker`, `prepare`, `finalize`, and `scrub`) now resolves `final_slice_t1.txt` via `load_protected()`, unions `identity_registry.parquet`, `placeholder_answers.parquet`, and both `molecule_key` and `inchikey14` from `combined.parquet`, enforces single-pass tautomer-canonical SMILES + isotope + `<3`-atom + charge + kekulization guards, and clips negative raw peaks at `[M-H]- + 0.05 Da` before merging and cleaning. Running `simulate_factory.py scrub --out build/sim_factory --processes 28` (`888.3 s` CPU, `0 CU`) remediated all four parquets in place: **`694` structures removed** (`115` raw banned keys, `194` canonical-SMILES tautomer/alias leaks, `382` isotopes, `3` `<3`-atom diatomics) and **`3,800,806` negative `[M]-.` peaks clipped** (`1,769,976` on `neg_mh` + `2,030,830` on `neg_formate`, `0` spectra emptied).
   - **Note on prior `Exp 2` (`PR #18`):** `Ranker-v2` (`ranker_v2_mp50_35_15` and `ranker_v2_mp60_40`) trained on the initial pre-scrub parquets before this remediation; any future clean `Ranker-v2` retrain reads the post-scrub `814,289`-molecule, zero-leakage, `[M]-.`-clean tables below.
3. **Zero-hydrogen guard (`1,046` kept for `[M+H]+` only after scrub):** Perhalogenated molecules with `0` hydrogen atoms are kept for `[M+H]+` (`814,289` molecules) and skipped for `[M-H]-` and `[M+CH2O2-H]-` (`813,243` molecules); while formate adduct formation `[M+HCOO]-` does not require H, CID dissociation (`[M+HCOO]- -> [M-H]- + HCOOH`) and `s2_neg`'s unified `[F-H]-` fragment physics require `total_hs >= 1`.

## Final Post-Scrub Outputs (`build/sim_factory/`)

All outputs live under `/home/dean/mass-spec-exp-sim-factory/build/sim_factory/` (`2.221 GiB` across the four parquets; peak disk stayed under `2.7 GB` because each dataset's 16 shard directories were deleted immediately after verified merge). Every spectra table uses exact `TRACK2_SCHEMA` (`float32` peaks, `zstd` compression, canonical `clean/adducts.py` adduct strings, `instrument_class="timsTOF"`, top-100 cleaned peaks via `clean.peaks.clean_peaks`).

| Dataset | Output File | Adduct | Molecules | Spectra Rows | Size | Median Peaks (`20/40/60/sum`) | Median Energy Cos (`20-40 / 40-60 / 20-60`) | File SHA-256 |
|---|---|---|---:|---:|---:|---|---|---|
| `pos_mh` | `simulated_s3_arm3_pos_mh.parquet` | `[M+H]+` | `814,289` | `3,257,156` | `992 MiB` (`1.040 GB`) | `24 / 55 / 70 / 71` | `0.6865 / 0.8101 / 0.3185` | `010aec83411a35bc6426163eaa9e888040f9f15f87f3da27ed9adc0231955833` |
| `neg_mh` | `simulated_s2_neg_mh.parquet` | `[M-H]-` | `813,243` | `3,252,972` | `696 MiB` (`0.730 GB`) | `10 / 27 / 40 / 36` | `0.6831 / 0.8188 / 0.2870` | `d6f24a3b963223a45899f3e2f82465d79a9ee3da33d85630be9d8c47e68cd306` |
| `neg_formate` | `simulated_s2_neg_formate.parquet` | `[M+CH2O2-H]-` | `813,243` | `3,252,972` | `560 MiB` (`0.587 GB`) | `6 / 18 / 31 / 25` | `0.7467 / 0.7815 / 0.2688` | `bdaea5ddc3e07b0d713138a51744a606d2db9983345629d85c228c77c024fd63` |
| Molecules | `simulated_molecules.parquet` | `has_pos_mh`, `has_neg_mh`, `has_neg_formate` | `814,289` | — | `25.8 MiB` (`27.0 MB`) | — | — | `b4985aa26891ae0427431c6123fcae7f2bda08948415adf3f6cb28f446b4c761` |
| Manifest | `factory_manifest.json` | — | — | `9,763,100` | `10.0 KB` (`10,005 B`) | — | — | — |

### Post-Scrub Verification Summary

Every dataset passed streaming integrity checks with:
- **`0` leaked raw keys, `0` tautomer-canonicalized eval/protected/library overlaps, `0` isotopes, and `0` `<3`-atom molecules** (`zero_leakage_verified=true` across `final_slice_t1.txt`, `identity_registry.parquet`, `placeholder_answers.parquet`, all 6 eval datasets, and `combined.parquet` `molecule_key` + `inchikey14`),
- **`0` negative peaks above `[M-H]- + 0.05 Da`** across all `6,505,944` negative spectra (`0` spectra emptied by clipping),
- **`0.0%` failed or emptied spectra**, **`0` duplicate `(molecule_key, adduct, variant)` rows**, **`0` NaN, Inf, non-positive, or empty peak arrays**, and **`100%` base peaks equal to `1.0`** (within `float32` tolerance),
- **Exact precursor m/z ranges:** `[158.01, 1159.91]` for `[M+H]+`, `[155.99, 1157.90]` for `[M-H]-`, and `[202.00, 1203.90]` for `[M+CH2O2-H]-`,
- **Clear CID energy progression** on all three adducts (`cos(20, 60)` = `0.269–0.319` vs. `cos(40, 60)` = `0.782–0.819`), with `[M+CH2O2-H]-` exhibiting softer 20 eV fragmentation (`median 6 peaks`) than `[M-H]-` (`median 10 peaks`).

## Colab Execution, Throughput, and Compute Units

The factory ran via [`scripts/colab_factory.py`](scripts/colab_factory.py) using **4 persistent Colab GPU VMs** (`2× L4 + 2× T4`, session names `e2a-w{0..3}-r{0,1}-*`, isolated `--config` per worker; `w2` rebooted cleanly once from `r0` to `r1`) pulling from a shared queue of **`48` micro-shards** (`16` shards × `3` datasets, ~`51k` molecules / ~`153k` simulations per shard) with non-TF32 fp32 (`allow_tf32=False`) and molecule-grouped batching (`features_of()` computed strictly once per molecule across `20, 40, 60 eV`):

| Dataset | `NVIDIA L4` (`gpu_procs=2`) | `Tesla T4` (`gpu_procs=1`, RAM-guarded) |
|---|---|---|
| `pos_mh` (`s3_arm3`) | `12` shards (`1,833,714` sims), **`473.3 sims/s`**, `2,077 MB` peak VRAM | `4` shards (`611,235` sims), **`134.1 sims/s`**, `1,008 MB` peak VRAM |
| `neg_mh` (`s2_neg`) | `12` shards (`1,831,380` sims), **`428.6 sims/s`**, `2,156 MB` peak VRAM | `4` shards (`610,389` sims), **`125.1 sims/s`**, `1,055 MB` peak VRAM |
| `neg_formate` (`s2_neg`) | `13` shards (`1,983,906` sims), **`427.4 sims/s`**, `2,161 MB` peak VRAM | `3` shards (`457,863` sims), **`126.4 sims/s`**, `1,039 MB` peak VRAM |
| **Total** | **`37/48` shards (`77.1%`)** | **`11/48` shards (`22.9%`)** |

- **Total wall-clock time:** `9,753.1 s` (`2 h 42 m 33 s`) end-to-end across all `7,328,487` simulations, CPU cleaning, verified downloads, merges, and finalization (plus `888.3 s` local CPU scrub remediation).
- **L4 throughput gain:** molecule-grouped batching raised `L4` throughput on `[M+H]+` from `418.6 sims/s` (prior Track 2 run) to **`473.3 sims/s`** (`+13.1%`) with identical non-TF32 fp32 parity.
- **Compute units:** account balance moved from `2,326.14 CU` to `2,305.65 CU` (`20.49 CU` account-wide delta, which also includes concurrent `Exp 2b` running on its own `L4` VM; our 4 `e2a-*` VMs consumed `~15–16 CU`, well within the `45 CU` cap). All `e2a-*` Colab sessions stopped cleanly (`0` active `e2a-*` sessions remaining).

## Scope and Tests

- Shared negative-mode `pipeline/glacier/timstof.py` and `pipeline/tests/test_glacier_neg.py` were merged from `main` (PRs `#14` and `#15`), keeping this PR cleanly scoped to `pipeline/results/sim_factory/` and [`pipeline/tests/test_sim_factory.py`](../../tests/test_sim_factory.py) (`5 passed`, covering `final_slice_t1.txt` / `CASMI 2022` tautomer / isotope / diatomic zero-leakage filtering, negative `[M]-.` peak clipping, SHA-256 tamper rejection, duplicate-shard rejection, and 2-shard × 3-adduct CPU parity + finalize).
