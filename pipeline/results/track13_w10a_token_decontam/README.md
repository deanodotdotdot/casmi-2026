# W10-A Results: Idea #64 — Decontaminating 100%-e180 `instrument_timsTOF` Token on Shipped Stereo-Intact `ens4_AB_ema` + `FLARE v1/v2`

- **Verdict:** **`DROP`** (exact architectural & empirical no-op on shipped stereo-intact checkpoints; 0.0 GPU CU, 0 CASMI reads, 0 production files modified)
- **Branch:** `exp-w10a-token-decontam`
- **Track:** Track 1 (Idea #64)
- **Kill gate:** `DROP` if 5-fold OOF `enveda_0_4 noref < +0.0030`, `timsbench < 0.0000`, or pre-shortlist `K=100` recall drops on `enveda_0_4`. Actual `enveda_0_4 noref = +0.0000 [+0.0000, +0.0000]` (`< +0.0030`).

---

## 1. Root-Cause Finding (0-CU Architectural & Tensor Audit)

All **6** shipped stereo-intact (`strip_stereo=False`) neural checkpoints in the production stack (`wave_d_s4_t1a`, `wave_d_s4_t1a_v2_t1c`, `wave_d_s4_t1a_v2_t1c_reach_v2`) were trained with **`use_instrument_token = False`** and contain **zero** instrument embedding parameters in their `state_dict`:

| Checkpoint | `use_instrument_token` | `instrument_vocab_size` | Instrument keys in `state_dict` | Condition keys in `state_dict` |
|---|---:|---:|---|---|
| `isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt` | `False` | `0` | `{}` | `adduct (52,1024)`, `energy (31,1024)` |
| `isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt` | `False` | `0` | `{}` | `adduct (52,1024)`, `energy (31,1024)` |
| `isomer_rank/ranker/sim67.pt` | `False` | `0` | `{}` | `adduct (52,1024)`, `energy (31,1024)` |
| `isomer_rank/ranker/final30B.pt` | `False` | `0` | `{}` | `adduct (52,1024)`, `energy (31,1024)` |
| `flare/flare_v1_last.pt` | `False` | `0` | `{}` | `adduct (52,1024)`, `energy (31,1024)` (`uses_molecule_conditioning=False`) |
| `flare/flare_v2_ema.pt` | `False` | `0` | `{}` | `adduct (52,1024)`, `energy (31,1024)` (`uses_molecule_conditioning=False`) |
| *(ref, dropped v3.1)* `ranker_v31_seed{A,B}_best_ema.pt` | `True` | `8` | `spectrum_encoder.tokens.instrument.weight (8,1024)` | `adduct`, `instrument`, `energy` |
| *(ref, dropped v3.1)* `flare_v31_seedB_best_ema.pt` | `True` | `8` | `spec_encoder.tokens.instrument (8,1024)`, `mol_encoder.conditioner.{in,out}_instrument` | `adduct`, `instrument`, `energy` + FiLM |

In both `pipeline/isomer_rank/model.py:161` and `pipeline/flare/model.py:210`, `ConditionTokens.forward()` executes:
```python
toks = [self.adduct(adduct)] + ([self.instrument(instrument)] if self.instrument is not None else []) + [e]
```
When `self.instrument is None`, the `instrument` tensor is completely ignored. Thus `ranker_instrument_override` and `flare_instrument_override` — whether `timsTOF->QTOF`, `timsTOF->unknown`, or `0.5*timsTOF + 0.5*QTOF` interpolation — are **exact bit-for-bit no-ops** (`max_abs_diff == 0.0`) on the shipped stereo-intact stack.

**Why W9-A saw `+0.0494` / `+0.0129` on `timsTOF->QTOF`:** W9-A's pilot checkpoints (`ranker_b_g2pilot_ema.pt`, `flare_v2_g2pilot_ema.pt`, dropped under `w9a-g2pack-50k-pilot-03dec`) enabled `use_instrument_token=True` (8-row vocab) during warm-start retraining on 100%-`e180` `timsTOF` replay. The shipped `ens4_AB_ema` + `FLARE v1/v2` checkpoints never had an instrument token, so they are already immune to `instrument_timsTOF` contamination.

---

## 2. Empirical Parity & Override-Invariance Verification (`dev04_cube`)

Verified on real `timsTOF` queries (`enveda_natural_products`: 171 mols, 432 `timsTOF` spectra, 19,501 rows; `timsbench_plant_standards`: 17 mols, 44 `timsTOF` spectra, 2,189 rows; `strip_stereo=False`):

| Model / Channel | `enveda` cube parity (`override=None`) | `timsbench` cube parity (`override=None`) | `max_abs_diff` (`timsTOF->QTOF`) | `max_abs_diff` (`timsTOF->unknown`) |
|---|---:|---:|---:|---:|
| `ranker_v2_v2_A_best_ema.pt` (`cos_A_ema`) | `4.768e-07` (`<1e-5` PASS) | `4.172e-07` (`<1e-5` PASS) | `0.0` (exact) | `0.0` (exact) |
| `ranker_v2_v2_B_best_ema.pt` (`cos_B_ema`) | `4.768e-07` (`<1e-5` PASS) | `3.576e-07` (`<1e-5` PASS) | `0.0` (exact) | `0.0` (exact) |
| `sim67.pt` (`cos_sim67`) | `5.364e-07` (`<1e-5` PASS) | `2.980e-07` (`<1e-5` PASS) | `0.0` (exact) | `0.0` (exact) |
| `final30B.pt` (`cos_final30B`) | `4.768e-07` (`<1e-5` PASS) | `3.576e-07` (`<1e-5` PASS) | `0.0` (exact) | `0.0` (exact) |
| `flare_v1_last.pt` (`flare_v1_score_legacy`) | `5.126e-06` (`<1e-5` PASS) | `1.192e-07` (`<1e-5` PASS) | `0.0` (exact) | `0.0` (exact) |
| `flare_v2_ema.pt` (`flare_v2_score_fe`) | `3.159e-06` (`<1e-5` PASS) | `1.192e-07` (`<1e-5` PASS) | `0.0` (exact) | `0.0` (exact) |

- **Pre-shortlist `K=100` recall (exact `0.0000` delta under all overrides):**
  - `enveda_0_4`: `169 / 171` (`0.988304` of all mols; `169 / 169 = 1.000000` of pool-present), `delta = +0.0000`
  - `timsbench`: `17 / 17` (`1.000000`), `delta = +0.0000`
  - `np_0_4` (`public_natural_products`): `818 / 866` (`0.944573` of all mols; `818 / 851 = 0.961222` of pool-present), `delta = +0.0000`

---

## 3. Official `dev04_cube` Judge Readings (`judge_cube_dev04_w10a_noop.json`)

Because all 6 shipped ranker and FLARE channels are bit-for-bit identical (`max_abs_diff == 0.0`) under every instrument override (`timsTOF->QTOF`, `timsTOF->unknown`, `0.5*timsTOF + 0.5*QTOF`), every variant equals the baseline identically against both `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c` (and any 5-fold OOF selection or 4-weight spectral `combiner_v2` refit over identical channels is degenerate with `+0.0000` lift):

| Slice | `N` | `noref` Diff `[95% CI]` | `twins` Diff `[95% CI]` | `nolib` Diff `[95% CI]` |
|---|---:|---|---|---|
| `enveda_0_4` | 168 | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `timsbench` | 17 | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_0_4` | 1029 | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_cho` | 717 | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_chno` | 277 | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `dev_pubchem_only` | 501 | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |

---

## 4. Proposed `pipeline/docs/graveyard.jsonl` Entry

```json
{"id": "w10a-token-decontam-03dec", "date": "2026-12-03", "track": "track1", "branch": "exp-w10a-token-decontam", "verdict": "DROP", "summary": "Idea #64 (0-CU audit): All 6 shipped stereo-intact checkpoints (ranker_v2_v2_{A,B}_best_ema.pt, sim67.pt, final30B.pt, flare_v1_last.pt, flare_v2_ema.pt) were trained with use_instrument_token=False and have 0 instrument embedding parameters (verified both structurally and empirically on dev04_cube enveda + timsbench: cube parity <=5.13e-6, timsTOF->QTOF and timsTOF->unknown max_abs_diff == 0.0 exact). W9-A's +0.0494/+0.0129 timsTOF->QTOF lift applied only to W9-A's use_instrument_token=True warm-start pilot checkpoints. Do not re-run instrument_override sweeps on shipped ens4_AB_ema or FLARE v1/v2."}
```

## 5. Artifacts
- Audit script: `pipeline/results/track13_w10a_token_decontam/audit_w10a_token_decontam.py`
- Full audit report: `pipeline/results/track13_w10a_token_decontam/audit_report.json`
- Official judge record: `pipeline/results/track13_w10a_token_decontam/judge_cube_dev04_w10a_noop.json`
- Structured summary: `pipeline/results/track13_w10a_token_decontam/summary.json`
