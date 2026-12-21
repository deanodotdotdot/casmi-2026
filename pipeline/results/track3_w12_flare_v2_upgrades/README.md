# W12 FLARE v2 Upgrades Results (`#14a` Real-timsTOF SSL + `#60` Real timsTOF + `#17` Multi-Spectrum Peak Cross-Attention)

- **Verdict:** **`DROP`** (both Arm A MultiSpec and Arm B SSL-FT fail `dev04_cube` gates across all 10 integration modes; 0 CASMI reads)
- **Branch:** `exp-w12-flare-v2-upgrades`
- **Track:** Track 3 (4 Dec 2026 Ruling Priority 4)

---

## 1. Training Health Gates (All 3 Runs Passed Pre-Eval Gates #1 & #2)

- **Stage 1 (`#14a` DreaMS Masked-Peak SSL, `10,000 / 10,000` steps on `516,081` real Bruker timsTOF spectra: Piper 228k + TIMS-Bench 27 studies 288k):** `rc = 0`, `loss = 5.374`, `gate2_health.passed = True`, `flare_v2_ssl_ema.pt` (SHA-256 `1b65d958e569...`).
- **Stage 2 Arm B (`flare_v2_w12_ssl_ft_ema.pt`, `8,000 / 8,000` steps, `805k` COCONUT + leak-free real + `842` real timsTOF MetaSci+IIMN, `0` e180):** `rc = 0`, SHA-256 `23a0c75588c7...`, Gate #1 `spec_tokens=2.75%`, `spec_heads=49.59%`, `graphormer=4.71%`, `mol_heads=28.83%`, `scorer=9.19%`; Gate #2 `passed = True` (`scale = 79.39 / 150.0` unclamped); Gate #4 `std_ratio = 1.2055 <= 1.25` (PASS).
- **Stage 2 Arm A (`flare_v2_w12_multispec_ema.pt`, `8,000 / 8,000` steps, same data + `#17` `MultiSpecPeakCrossAttention`):** `rc = 0`, SHA-256 `51a5696893b0...`, Gate #1 `multispec_attn=41.23%`, `spec_heads=49.42%`, `graphormer=4.82%`, `mol_heads=31.73%`, `scorer=10.38%`; Gate #2 `passed = True` (`scale = 72.94 / 150.0` unclamped); Gate #4 `std_ratio = 1.5025 > 1.25` (FAIL raw; variance-matched in all blends).

---

## 2. Official `dev04_cube` Results (`judge.py cube --tier dev04 --baseline wave_d_s4_t1a`, 0% Shrinkage, Frozen Priors)

*(Note: `dev04_cube` official baseline is `wave_d_s4_t1a`; `batch_delta_net`/`lib_t1a_v2` channels are not installed in `dev04_cube`, and `nolib` mode is library-independent.)*

### Arm A (`flare_v2_w12_multispec_ema.pt` — `#14a` SSL + `#60` timsTOF + `#17` MultiSpec)
- **Standalone raw MRR@25 vs shipped `flare_v2_ema.pt`:** `np_0_4 -0.0210`, `np_cho -0.0221`, `enveda_0_4 -0.0117`, `timsbench -0.1401`, `gnps_0_4 +0.0058`, `dev_pubchem_only -0.0161`.

| Variant | Verdict | `np_0_4` (`noref` `[95% CI]` / `twins` / `nolib`) | `np_cho` (`noref` / `nolib`) | `enveda_0_4` (`noref` / `twins`) | `timsbench` (`noref`) | `gnps_0_4` (`noref`) | `dev_pubchem_only` (`noref`) |
|---|---|---|---|---|---|---|---|
| `replace_vm` (100%) | DROP | `-0.0026 [-0.0074,+0.0021]` / `-0.0017` / `-0.0017` | `-0.0022` / `-0.0010` | `-0.0191` / `-0.0080` | `-0.0098` | `+0.0042` | **`+0.0136`** |
| `blend50_vm` (50/50) | DROP | `-0.0009 [-0.0047,+0.0028]` / `-0.0001` / `-0.0002` | `+0.0003` / `+0.0013` | `-0.0129` / `-0.0037` | `-0.0098` | `+0.0039` | **`+0.0117`** |
| `w05_vm` (5%) | INCONCLUSIVE | `-0.0005 [-0.0017,+0.0003]` / `-0.0001` / `-0.0005` | `+0.0001` / `+0.0001` | `-0.0034` / `-0.0004` | `+0.0000` | `+0.0008` | `+0.0012` |
| `w10_vm` (10%) | DROP | `-0.0009 [-0.0025,+0.0003]` / `-0.0001` / `-0.0009` | `-0.0005` / `-0.0005` | `-0.0064` / `-0.0004` | `+0.0000` | `+0.0013` | `+0.0026` |
| `w15_vm` (15%) | DROP | `-0.0002 [-0.0020,+0.0015]` / `+0.0007` / `+0.0004` | `+0.0005` / `+0.0013` | `-0.0064` / `-0.0004` | `-0.0098` | `+0.0019` | `+0.0045` |
| `oof_np_only_vm` (`w=0.20..0.25`) | DROP | `-0.0006 [-0.0028,+0.0014]` / `+0.0003` / `-0.0002` | `+0.0006` / `+0.0011` | `-0.0095` / `-0.0035` | `-0.0098` | `+0.0023` | `+0.0060` |
| `oof_k2_vm` (`K>=2` gated, `w=0.20..0.25`) | DROP | `-0.0004 [-0.0026,+0.0016]` / `+0.0003` / `+0.0000` | `+0.0009` / `+0.0015` | `-0.0092` / `-0.0032` | `+0.0000` | `+0.0013` | `+0.0034` |
| `w10_k2_vm` (`K>=2` gated 10%) | INCONCLUSIVE | `-0.0008 [-0.0025,+0.0003]` / `-0.0000` / `-0.0008` | `-0.0004` / `-0.0004` | `-0.0061` / `-0.0001` | `+0.0000` | `+0.0004` | `+0.0014` |

### Arm B (`flare_v2_w12_ssl_ft_ema.pt` — `#14a` SSL + `#60` timsTOF, no MultiSpec)
- **Standalone raw MRR@25 vs shipped `flare_v2_ema.pt`:** `timsbench +0.0171`, `gnps_0_4 +0.0166`, `dev_pubchem_only +0.0043`, `enveda_0_4 -0.0027`, `np_0_4 -0.0171`, `np_cho -0.0193`.

| Variant | Verdict | `np_0_4` (`noref` `[95% CI]` / `twins` / `nolib`) | `np_cho` (`noref` / `nolib`) | `enveda_0_4` (`noref` / `twins`) | `timsbench` (`noref`) | `gnps_0_4` (`noref`) | `dev_pubchem_only` (`noref`) |
|---|---|---|---|---|---|---|---|
| `replace_vm` (100%) | DROP | `-0.0055 [-0.0101,-0.0012]` / `-0.0040` / `-0.0046` | `-0.0061` / `-0.0055` | `-0.0149` / `-0.0038` | `-0.0098` | `+0.0046` | `+0.0098` |
| `blend50_vm` (50/50) | DROP | `-0.0036 [-0.0072,-0.0002]` / `-0.0022` / `-0.0027` | `-0.0039` / `-0.0034` | `-0.0150` / `-0.0038` | `-0.0098` | `+0.0031` | **`+0.0104`** |
| `w05_vm` (5%) | INCONCLUSIVE | `-0.0004 [-0.0016,+0.0004]` / `-0.0001` / `-0.0004` | `+0.0002` / `+0.0002` | `-0.0031` / `-0.0001` | `+0.0000` | `+0.0004` | `+0.0012` |
| `oof_np_only_vm` (`w=0.25`) | DROP | `-0.0017 [-0.0043,+0.0006]` / `-0.0012` / `-0.0000` | `-0.0011` / `+0.0007` | `-0.0097` / `-0.0035` | `-0.0098` | `+0.0023` | `+0.0067` |
| `oof_k2_vm` (`K>=2` gated, `w=0.25`) | DROP | `-0.0015 [-0.0040,+0.0008]` / `-0.0012` / `+0.0003` | `-0.0007` / `+0.0011` | `-0.0094` / `-0.0032` | `+0.0000` | `+0.0012` | `+0.0028` |

---

## 3. Diagnosis & Proposed `pipeline/docs/graveyard.jsonl` Entry

1. **Both full-horizon (`8,000`-step) warm-start FLARE v2 arms consistently lift `gnps_0_4` (`+0.0042` to `+0.0046`) and `dev_pubchem_only` (`+0.0098` to `+0.0136`),** confirming genuine simulated/timsTOF representation transfer on PubChem-only & GNPS queries.
2. **However, BOTH arms consistently regress `enveda_0_4` (`-0.0031` to `-0.0191`) and fail to achieve CI-positive `np_0_4` or `np_cho` lift at any blend weight (`5%–100%`, OOF `np_0_4`-only, or `K>=2` multi-spectrum gated).** Warm-starting shipped `flare_v2_ema.pt` (trained at `batch_size=512`, `36` epochs) at smaller batch size (`64`) after `516k` SSL shifts the spectrum-molecule alignment away from `enveda_0_4`.
3. **Ablation:** `#17` MultiSpec Peak Cross-Attention (Arm A) improved full-stack `np_0_4` (`-0.0026` vs `-0.0055`) and `np_cho` (`+0.0009` vs `-0.0007` at `oof_k2_vm`) over Arm B (no MultiSpec), but still regressed `enveda_0_4` (`-0.0092` to `-0.0191`).

```json
{"id": "w12-flare-v2-ssl-multispec-04dec", "date": "2026-12-04", "track": "track3", "branch": "exp-w12-flare-v2-upgrades", "verdict": "DROP", "summary": "Full-horizon Stage 1 #14a DreaMS masked-peak SSL (10k steps on 516k real Bruker timsTOF: Piper 228k + TIMS-Bench 27 studies 288k) + Stage 2 8k-step FLARE v2 fine-tuning (805k COCONUT + leak-free real + 842 real timsTOF MetaSci+IIMN, 0% e180) with (Arm A) and without (Arm B) #17 MultiSpecPeakCrossAttention passed all Gate #1/#2 health checks, lifted gnps_0_4 (+0.0042..+0.0046) and dev_pubchem_only (+0.0098..+0.0136), but regressed enveda_0_4 (-0.0031..-0.0191) and failed CI-positive np_0_4/np_cho lift across all 10 integration modes (replace_vm, blend50, w=5/10/15%, OOF np_0_4-only, K>=2 gated)."}
```
