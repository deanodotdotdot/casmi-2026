# W13-C3 — GLACIER v3 (`PG-04` Fragment-Subgraph Init & `inten_encoder` Re-Collapse Fix, `[M+H]+`)

**Verdict:** **Definitive `DROP` (`KILL` on mandatory `0-CU` `PG-04` fast kill-gate in BOTH `run1` [`<= 1.76 CU`] and `run2` [`1.0 CU`]; stopped before `~15–20 CU` paired `dev04` re-sim; `0` `dev04`/CASMI reads, `0` `main/build/` writes).**
**Branch:** `exp-w13c-glacier-v3-fragattn`
**Scope:** Positive mode `[M+H]+` only (`s3_arm3_v2.pt` warm-start; negative `[M-H]-` `s3_neg_v2.pt` untouched; bond-cleavage DAG enumerator untouched per `PG-04` `<= 3.1%` ceiling).

---

## 0. Run 2 (`pack_pos_v2`, `N = 367` Held-Out `IK14`-Disjoint Pairs) & Run 1 Summary

### Run 2 Colab L4 Training (`3,000` steps, `23m 13s`, `1.0 CU`, `init_gate_logit = -1.0`, `lambda_diff = 2.0`, `lambda_anchor = 0.05`, `lambda_anticollapse = 0.5`)
- **`pipeline/model_health.py` (`PASS` on BOTH `run2/best.record.json` and `run2/last.record.json`, step 3000):**
  - Gate #1 (`rel_l2 >= 0.01`): `inten_root_module = 0.0232`, `conditioning_and_token_mapper = 0.0238`, `inten_decoder_and_heads = 0.0445`, `v3_frag_skip_projections = 4.1538` (`frag_subgraph_proj.weight` norm `3.2675`, `post_decoder_skip_proj.weight` norm `2.5386`), `v3_inten_encoder_gate = 0.2643`.
  - Gate #2 (scalars): `inten_encoder_gate = 0.3239` in `[0.0, 1.0]` (moved cleanly from `0.2689`, `> 27%` headroom from `0.0`).
  - Conditioning norms: `inten_group_embed.weight = 28.4254`, `token_mapper.weight = 34.3485`, `token_mapper.timstof_col = 0.8423`; all 10 trainable module groups `grad_flow_verified = true`.
- **Mandatory `PG-04` Fast Kill-Gate ([`pg04_gate_report_run2.json`](pg04_gate_report_run2.json), `0 CU`, `N = 367` strictly `IK14`-disjoint held-out `library` CHO pairs):**

| Slice | Metric | `s3_arm3_v2.pt` | `run2 best.pt` | Delta | Gate Target | Status |
|---|---|---:|---:|---:|---|---|
| Held-out `IK14`-disjoint `library` CHO (`367` pairs / `615–623` dec) | `sim_wins` | `0.7183` | `0.6732` | **`-0.0451`** | `>= +0.025` | **FAIL** |
| Held-out `IK14`-disjoint `library` CHO (`2,480–3,698` active diff-sub) | `hidden` active med cos | `0.9235` | **`0.8204`** | **`-0.1031`** | `< 0.91` | **PASS** |
| Held-out `IK14`-disjoint `library` CHO | `token_in` / `post_decoder` med cos | `0.9945` / `0.8126` | `0.9580` / `0.7523` | `-0.0365` / `-0.0603` | — | — |
| Held-out `IK14`-disjoint `library` CHO | `sim_isomer_cos_mean` / `both_pred` | `0.7410` / `0.4851` | `0.6782` / `0.3734` | `-0.0628` / `-0.1117` | — | — |
| Full `PG-04` `library` CHO parity (`626` pairs / `1,088–1,102` dec) | `sim_wins` | `0.7273` | `0.6866` | **`-0.0407`** | `>= +0.025` | **FAIL** |
| Full `PG-04` `library` CHO parity (`2,229–3,170` active diff-sub) | `hidden` active med cos | `0.9396` | `0.8416` | `-0.0980` | `< 0.91` | **PASS** |
| Held-out `val_spectra.parquet` (`timsTOF`, `0` train overlap) | `val_timstof_cos` | `0.67941` | `0.70226` | **`+0.02285`** | `>= -0.005` | **PASS** |

**Scientific Conclusion (Definitive `DROP` — do NOT spend `~15–20 CU` on paired `dev04` re-sim or resume to 6,000 steps):**
`run2` completely broke `PG-04`'s two-stage representation collapse (`hidden` active median cos dropped `-0.1031` to `0.8204`, `token_in` `-0.0365`, `post_decoder` `-0.0603`, `both_pred` `-0.1117`) while lifting held-out `val_timstof_cos` (`+0.0229`), **yet held-out close-isomer `sim_wins` dropped `-0.0451` (`0.7183 -> 0.6732`, `N = 367` pairs; `-0.0407` even on full `626`-pair parity)**. Suppressing cross-fragment `inten_encoder` self-attention (`gate = 0.3239`) decorrelates per-fragment embeddings, but `inten_encoder`'s cross-fragment competition is required to calibrate relative peak intensities across the whole spectrum; removing it makes simulated spectra noisier (`val_cos_all = 0.5938` vs `run1`'s `0.6552`) and degrades isomer-picking accuracy.

### Proposed `graveyard.jsonl` Entry (for integrator)
```json
{"id": "w13c3-glacier-v3-fragattn-04dec", "date": "2026-12-04", "track": "track3", "idea": "W13-C3", "verdict": "DROP", "reason": "GLACIER v3 [M+H]+ warm-start with frag_subgraph_init + post_decoder_skip + gated inten_encoder + close-isomer diff/anti-collapse loss failed mandatory 0-CU PG-04 fast kill-gate in BOTH run1 (<=1.76 CU) and run2 (1.0 CU; saved ~15-20 CU paired dev04 re-sim; 0 dev04/CASMI reads; model_health PASS on both). Run1 (init_gate_logit=+2.0->0.8891) lifted val_timstof_cos +0.0348 (+0.0907 non-e180) but inten_encoder still re-collapsed post_decoder (hidden cos 0.9447->0.9340 held-out, 0.9396->0.9216 full; sim_wins +0.0126 full < +0.025). Run2 (pack_pos_v2 with 367 strictly IK14-disjoint held-out library CHO pairs, init_gate_logit=-1.0->0.3239, lambda_diff=2.0, lambda_anchor=0.05, lambda_anticollapse=0.5) COMPLETELY broke representation collapse (hidden active median cos 0.9235->0.8204 [-0.1031], both_pred 0.4851->0.3734) and lifted val_timstof_cos +0.0229, YET held-out close-isomer sim_wins DROPPED 0.7183->0.6732 (-0.0451; full 626-pair parity -0.0407). Suppressing cross-fragment inten_encoder mixing decorrelates fragment embeddings at the cost of global relative-intensity calibration.", "record": "pipeline/results/track3_w13c_glacier_v3/README.md"}
```

---

## 0b. Run 1 Results (`pg04_gate_report_run1.json`, `<= 1.76 CU`)

### Colab L4 Training (`run1`, `3,000` steps, `17.7 min` GPU / `22m 57s` wall, `<= 1.76 CU`)
- Validation progression (`step 0 -> best step 2500 -> step 3000`):
  - `val_cos_all`: `0.63147 -> 0.65517 (+0.0237) -> 0.65578`
  - `val_cos_timstof`: `0.68904 -> 0.72267 (+0.0336) -> 0.72175`
  - `val_cos_non_e180_timstof`: `0.56550 -> 0.65623 (+0.0907) -> 0.65564`
  - `inten_encoder_gate`: `0.8808 -> 0.8891 -> 0.8903` (moved slightly **up** rather than down)

### `pipeline/model_health.py` (`PASS` on BOTH `best.record.json` and `last.record.json`)
- **Gate #1 (`rel_l2 >= 0.01`, `best.pt` / `last.pt`):**
  - `inten_root_module`: `0.0186` / `0.0207`
  - `conditioning_and_token_mapper`: `0.0207` / `0.0226`
  - `inten_decoder_and_heads`: `0.0316` / `0.0349`
  - `v3_frag_skip_projections`: `2.8469` / `3.0828` (`frag_subgraph_proj.weight` norm `2.4781`, `post_decoder_skip_proj.weight` norm `1.3976`)
  - `v3_inten_encoder_gate`: `0.0409` / `0.0471`
- **Gate #2 (scalars):** `inten_encoder_gate = 0.8891` (`best`) / `0.8903` (`last`) in `[0.0, 1.0]` (`> 10%` headroom from `1.0`).
- **Conditioning norms (`best.pt`):** `inten_group_embed.weight = 28.4258`, `token_mapper.weight = 34.3581`, `token_mapper.timstof_col = 0.8358`; all 10 trainable module groups `grad_flow_verified = true`.

### Mandatory `PG-04` Fast Kill-Gate ([`pg04_gate_report.json`](pg04_gate_report.json), `0 CU`, `0` dev04/CASMI reads)

| Slice | Metric | `s3_arm3_v2.pt` | `glacier_v3 best.pt` | Delta | Gate Target | Status |
|---|---|---:|---:|---:|---|---|
| Held-out `IK14`-disjoint `library` CHO (`8` pairs / `16` dec) | `sim_wins` | `0.8125` | `0.7500` | **`-0.0625`** | `>= +0.025` | **FAIL** |
| Held-out `IK14`-disjoint `library` CHO (`243–286` active diff-sub) | `hidden` active med cos | `0.9447` | `0.9340` | `-0.0107` | `< 0.91` | **FAIL** |
| Held-out `IK14`-disjoint `library` CHO | `token_in` / `post_decoder` med cos | `0.9692` / `0.8315` | `0.9627` / `0.8299` | `-0.0065` / `-0.0016` | — | — |
| Held-out `IK14`-disjoint `library` CHO | `both_pred_active_rate` | `0.5909` | `0.3992` | `-0.1917` | — | — |
| Full `PG-04` `library` CHO parity (`626` pairs / `1,065–1,102` dec) | `sim_wins` | `0.7273` | `0.7399` | `+0.0126` | `>= +0.025` | **FAIL** |
| Full `PG-04` `library` CHO parity (`2,444–3,170` active diff-sub) | `hidden` active med cos | `0.9396` | `0.9216` | `-0.0180` | `< 0.91` | **FAIL** |
| Full `PG-04` `library` CHO parity | `token_in` / `post_decoder` med cos | `0.9927` / `0.8412` | `0.9731` / `0.8189` | `-0.0196` / `-0.0223` | — | — |
| Full `PG-04` `library` CHO parity | `sim_isomer_cos_mean` / `both_pred` | `0.7405` / `0.5454` | `0.6729` / `0.4816` | `-0.0676` / `-0.0638` | — | — |
| Held-out `val_spectra.parquet` (`timsTOF`, `0` train overlap) | `val_timstof_cos` | `0.68062` | `0.71538` | **`+0.03476`** | `>= -0.005` | **PASS** |

**Why `KILL`:** Single-spectrum reconstruction + anchor loss (`16` replay rows) dominated the close-isomer differential loss (`4` pairs from `1,330` measured pairs), keeping `inten_encoder_gate` at `0.8891` (up from `0.8808`). As a result, `inten_encoder` continued to re-collapse `post_decoder` (`0.8189 -> 0.9216` full library; `0.8299 -> 0.9340` held-out), failing both the `< 0.91` anti-collapse gate and the `>= +0.025` close-isomer `sim_wins` gate. Stopping here saved `~15–20 CU` of paired `dev04` re-simulation.

---

## 1. Architecture (`pipeline/glacier/timstof.py`)

Three backward-compatible, opt-in checkpoint metadata flags (all default `False` so `s3_arm3_v2.pt` and `s3_neg_v2.pt` load with exact `0.0` `max_abs_diff`):

1. **`frag_subgraph_init: bool = False`**: Fixes `PG-04`'s `token_in` collapse (`cos=0.9993`). Adds a zero-initialized learned projection `frag_subgraph_proj: Linear(2 * H, H)` over the concatenated mean-pooled `in_frag` and `boundary_in` atom embeddings from `inten_root_module`, added residually to `token_mapper(...)`. Bit-exact `0.0` diff at step 0.
2. **`post_decoder_skip: bool = False`**: Fixes `PG-04`'s `inten_encoder` re-collapse (`post_decoder` active `cos=0.8776` re-collapsed to `0.9598`). Adds a zero-initialized residual projection `post_decoder_skip_proj: Linear(H, H)` from `MembershipIntenDecoder` output directly into the pre-`output_map` representation. Bit-exact `0.0` diff at step 0.
3. **`inten_encoder_gate: bool = False`**: Adds an unconstrained scalar logit `inten_encoder_mix_logit` (initialized to `2.0`, `sigmoid(2.0) = 0.8808` — safely away from `[0.05, 0.95]` clamp headroom with non-vanishing gradient) gating the `inten_encoder` delta:
   `hidden = post_decoder + sigmoid(inten_encoder_mix_logit) * (inten_encoder(post_decoder) - post_decoder) + post_decoder_skip_proj(post_decoder)`.
   Step-0 cosine parity vs `s3_arm3_v2.pt` is `0.9973`.

All three flags round-trip through `TrainableGLACIER.save()`, `TrainableGLACIER.load()`, `TrainableGLACIER.upgrade_from_checkpoint()`, and `checkpoint_capabilities()`.

---

## 2. Clean `timsTOF`-First Training Pack & Loss

- **Pack builder:** [`build_pack.py`](build_pack.py) -> `build/w13c3_glacier_v3/pack_pos/` (**20.28 MB**, built locally in `63.1 s`, `0 CU`):
  - Zero Orbitrap->timsTOF synthetic translation (`PG-05` `NO_GO`).
  - Fail-closed zero-leakage ban set (`15,821` full / `15,821` IK14: `collect_banned_keys()` U `final_slice_t1.txt` U `dev04_cube` truth answers; `banned_overlap=0`, `final_slice_t1_overlap=0`, `dev04_overlap=0`, `train_val_ik14_overlap=0`, `casmi_files_read=0`).
  - `train_spectra.parquet`: **`43,473`** rows (`32,752` IK14, `12,667` CHO) — **`22,059` genuine `timsTOF`** (`real_combined_e180=21,545`, `real_metasci_timstof=259`, `real_timsbench_iimn=255`) + `13,971` `Orbitrap` + `7,443` `QTOF`.
  - `val_spectra.parquet`: **`4,795`** rows (`3,693` IK14: `timstof_e180=2,455`, `timstof_non_e180=67`, `multi_inst_real=2,273`).
  - `train_close_pairs.parquet`: **`1,330`** exact-condition (`(adduct, instrument, ce_ev)`) stereo-stripped `Tanimoto >= 0.5` close-isomer pairs (`209` genuine `timsTOF`); `train_hard_negatives.parquet`: `10,254` `PG-01` hard-negative molecules.
- **Trainer:** [`train_glacier_v3.py`](train_glacier_v3.py):
  - Precomputes deterministic `FRAGMENT_STAGE` bitmask proposals and step-0 teacher anchor top-40 spectra once, then offloads `FRAGMENT_STAGE` to CPU (zero live frozen model in training loop). Keeps saturated `output_ext_gate` frozen.
  - Balanced batching: `>= 50%` genuine `timsTOF` (`20%` non-`e180` timsTOF + `35%` `e180` timsTOF + `45%` `Orbitrap`/`QTOF` real).
  - Loss: `L_cos + 0.35 * L_entropy + 0.25 * L_anchor + 0.5 * L_diff` where `L_diff` combines `both_pred` penalty, `under_floor` focal recall, and pairwise InfoNCE margin on exact-condition close-isomer pairs (`Tanimoto >= 0.5`).
  - Saves `best.pt`, `last.pt`, `best.record.json`, `last.record.json`, `resume_state.pt`, and validates via `pipeline.model_health.check_record()`.

---

## 3. Fast Kill-Gate & Paired `dev04` Evaluation

1. **Mandatory fast kill-gate (`0 CU` / `< 2 min`):** [`eval_pg04_gate.py`](eval_pg04_gate.py) runs `PG-04`'s `library` CHO close-isomer benchmark (`626` pairs, `0` dev04 touches) + internal `_inten_forward(..., return_internals=True)` cosine collision hook + held-out `val_timstof_cos`. Requires:
   - `hidden` active different-subgraph median cosine `< 0.91` (from `0.9598`)
   - `library` CHO `sim_wins` gain `>= +0.025` (over `0.6809`)
   - `val_timstof_cos` delta `>= -0.005`
2. **Paired same-device `dev04` re-sim & judge:** [`eval_dev04_paired.py`](eval_dev04_paired.py) (only if kill-gate returns `PASS`).
3. **Colab launcher:** [`colab_train_glacier_v3.py`](colab_train_glacier_v3.py) using exact `ColabSession` bound methods (`--dry-run` verified).

---

## 4. Stage-1 Coordinator Launch Commands (After Reviewer `PASS`)

```bash
# 1. Build clean timsTOF-balanced positive pack locally (0 CU, CPU)
.venv/bin/python -I pipeline/results/track3_w13c_glacier_v3/build_pack.py

# 2. Dry-run Colab launcher (0 CU)
.venv/bin/python -I pipeline/results/track3_w13c_glacier_v3/colab_train_glacier_v3.py --dry-run

# 3. Coordinator-only Colab L4 training (~1.5-2.2 CU)
.venv/bin/python -I pipeline/results/track3_w13c_glacier_v3/colab_train_glacier_v3.py --gpu L4 --steps 3000

# 4. Fast PG-04 kill-gate BEFORE dev04 re-sim (0 CU)
.venv/bin/python -I pipeline/results/track3_w13c_glacier_v3/eval_pg04_gate.py \
  --base-ckpt build/glacier/s3_arm3_v2.pt \
  --v3-ckpt build/w13c3_glacier_v3/run1/best.pt \
  --val-parquet build/w13c3_glacier_v3/pack_pos/val_spectra.parquet \
  --out-json pipeline/results/track3_w13c_glacier_v3/pg04_gate_report.json
```
