# Wave 18B Class 2A Experiment 2 — `FIORA-timsTOF v2` (`w18b_c2a_fiora_ik14_v2`)

**Verdict: `KEEP` (default-OFF forward-physics slot integration; primary submission profile `w18_0500_lse_fiora_v2` stacking `alpha = 0.14`, `hybrid`, `max_spectra = 16`, `fill_na_k = True` directly onto the `0.500` champion `w18_c2a_full16_lse`, plus legacy `0.494` ablation profile `w18b_0494_fiora_v2` at `alpha = 0.15`, `entropy`).**

### Shipped Profile (`w18_0500_lse_fiora_v2`) & Documented Decision on Native `S_sel` Gate

- **Official `judge.py cube` (`judge_0500_lse_fiora_v2.json` vs `wave_d_s4_t1a` baseline, `dev04`):** Verdict **`KEEP`** (`NP04 noref +0.0313 [+0.0219, +0.0409]`, `Enveda 0.8583 [+0.0230]`, `TIMS Bench 0.9118 [+0.0000]`, `Public NP 0.7054 [+0.0336]`, `GNPS 0.6332 [+0.0133]`, `dev_0_4 0.6639 [+0.0188]`). Paired against `judge_0500_lse_base.json` (`w18_c2a_full16_lse` `0.500`):
  - `noref`: `Enveda +0.0010` (`0.8573 -> 0.8583`), `enveda_light_le348 +0.0084` (`0.8608 -> 0.8692`), `TIMS Bench +0.0000` (`0.9118`), `Public NP +0.0000` (`0.7054`), `GNPS +0.0033` (`0.6299 -> 0.6332`), `dev_0_4 +0.0023` (`0.6616 -> 0.6639`).
  - `twins`: `Enveda -0.0030` (`0.9360 -> 0.9330`, 1 molecule `-0.00298`, 0W/1L), `TIMS Bench +0.0000` (`1.0000`), `Public NP +0.0005` (`0.7702 -> 0.7707`), `GNPS +0.0021` (`0.6566 -> 0.6587`), `dev_0_4 +0.0015` (`0.7007 -> 0.7022`).
  - `nolib`: `Enveda +0.0060` (`0.9022 -> 0.9082`), `enveda_light_le348 +0.0127` (`0.8966 -> 0.9093`), `TIMS Bench +0.0000` (`0.9412`), `Public NP +0.0011` (`0.7484 -> 0.7495`), `GNPS +0.0038` (`0.6550 -> 0.6588`), `dev_0_4 +0.0032` (`0.6921 -> 0.6953`).
  - Exact judge commands (note `judge.py` prints `candidate: wave_d_s4_t1a` because `--hook` overlays the base preset):
    - Candidate (`w18_0500_lse_fiora_v2`): `.venv/bin/python -B -I pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a --hook pipeline.results.w18b_c2a_fiora_ik14_v2.judge_lse_fiora_hook:apply_lse_fiora_v2 --branch w18c-fiora-v2-merge --track track3 --out-json pipeline/results/w18b_c2a_fiora_ik14_v2/judge_0500_lse_fiora_v2.json --no-log`
    - Base (`w18_c2a_full16_lse`): `.venv/bin/python -B -I pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a --hook pipeline.results.w18b_c2a_fiora_ik14_v2.judge_lse_fiora_hook:apply_lse_only --branch w18c-fiora-v2-merge --track track3 --out-json pipeline/results/w18b_c2a_fiora_ik14_v2/judge_0500_lse_base.json --no-log`
- **Strict Nested 5-Fold OOF on top of `0.500` (`eval_lse_fiora_oof.json`, zero in-sample tuning, `timsbench` 100% zero-shot):**
  - `nested_oof_hybrid_grid` (`alpha in {0.0, 0.05, 0.10, 0.14, 0.15, 0.20}`): **4/5 folds (`0, 1, 2, 3`) and zero-shot `timsbench` independently chose `('hybrid', 0.14)`** (fold `4` chose `0.15`). Strict OOF deltas vs `0.500` (`noref`): `Enveda +0.00099 [-0.0079, +0.0099] (2W/1L)`, zero-shot `TIMS Bench +0.00000 (0W/0L)`, `Public NP -0.00004`, `GNPS +0.00402`, **`dev_0_4 +0.00283 [+0.00108, +0.00466]`**. In `twins` mode, OOF `Enveda` is `-0.00298 (0W/1L)` and `dev_0_4` is `+0.00198 (84W/54L)`.
  - `nested_oof_joint_grid` (selecting both metric and `alpha` out-of-fold): 4/5 folds chose `hybrid` (`0.14` × 3, `0.15` × 1), zero-shot `timsbench` chose `('hybrid', 0.14)`, strict OOF `dev_0_4 +0.00253 [+0.00063, +0.00453]`, `TIMS Bench +0.00000`, `Enveda -0.00198`.
  - **Honest board-forecast note:** Both `Enveda` (`+0.00099 noref` with 95% CI `[-0.0079, +0.0099]`, `-0.00298 twins` / `-0.0030` judge twins from 1 molecule `0W/1L`, `+0.00595 nolib`) and `TIMS Bench` (`+0.00000`, with 1 single-spectrum molecule nudging `-0.0098` at `alpha = 0.15/0.20` or under `entropy`) are effectively flat relative to `0.500`; treat the real-timsTOF forecast from those two sets alone as flat (`~+0.000` to `+0.001`), while the statistically significant gains come from `GNPS` (`+0.0033` judge / `+0.00424` `eval_lse_fiora_v2.json`), `dev_0_4` (`+0.0023` judge / `+0.00298 [+0.00117, +0.00470]` eval script, `nolib +0.0032` judge / `+0.00396 [+0.00184, +0.00596]` eval script), and `boardsim_ac dev_2_3` (`eval_lse_fiora_boardsim.json`: **`m7_probes +0.00424 [+0.00086, +0.00848]`** strictly cluster-CI-positive over `0.500`, `Class 1 +0.0020`, **`Class 2A +0.0074`**, `Class 2B +0.0049`, `Class 3A +0.0002`).
- **Explicit documented decision on native `S_sel` gate (`s_sel_scorecard_fiora_u16_hybrid.json` vs `*_rank_normal.json`):** Raw `fiora_u16_hybrid` (and raw `fiora_u16_entropy`) return `gate_stage0.go = False` on `S_sel` because their right-skewed raw similarity distributions widen the native `B_full` and foreign-donor `P1` CIs across zero (hybrid `P1` CI `[-0.0038, +0.0335]`). Applying zero-parameter `rank_normal` removes that skew and passes all 11/11 `S_sel` gates (`gate_stage0.go = True`, `p = 0.0020` hybrid / `0.0010` entropy, `P1/P2/P3 PASS`, knockoff `74.6×` / `78.1×`), proving genuine orthogonal spectral signal. Production intentionally ships raw per-molecule z-scored `hybrid` inside `combiner_v2`'s `glacier` slot (rather than whole-shortlist `rank_normal`) because whole-shortlist `rank_normal` destroys top-candidate confidence margins on multi-formula shortlists (`dev04_oof_fiora_u16_hybrid_rank_normal.json`: `Enveda -0.00918`), whereas raw per-molecule z-scoring preserves exact `(mu_g, sd_g)` (`stdR == 1.0`), keeps `exposure_did = -0.0198 z` (`train_pos`) / `-0.0117 z` (`real_non_e180`), `P3 blind == 0.0`, `P3 stereo == 0.0`, and wins strictly out-of-fold. We explicitly accept this native-vs-`rank_normal` `S_sel` gap for production deployment.
- **Live 3-molecule smoke of the actual shipped profile (`fast_live_smoke_0500_lse_fiora_v2.json`):** `w18_0500_lse_fiora_v2` vs `w18_c2a_full16_lse` (`2` TIMS Bench + `1` Enveda, `A_noref`, `--check-off-parity`): bit-exact OFF parity vs `main` (`all_equal = true`, `200/200` rows, `max_abs_diff = 0.0`), live ON updated `191/200` TIMS rows (`max_abs_diff = 0.394120`) and `100/100` Enveda rows (`max_abs_diff = 0.373275`), `MRR = 1.0`, `rank1_harm_count = 0`, peak RSS `14.47 GB` (identical to `14.47 GB` base).

## 1. Executive Summary

`FIORA-timsTOF v2` is a `16.01M`-parameter pure-PyTorch bond-cleavage forward physics simulator (8-layer Edge-GINE + 3-layer Fragment Competition Transformer, `<= 256` fragments per molecule, 4 carrier channels × 5 H-shifts, 28 parent neutral losses, continuous stepped collision energy, all 10 adducts, and instrument conditioning) trained exclusively on standard `IK14`-disjoint real measured spectra (`0` overlap with all `15,953` canonical banned keys, `0` CASMI reads, `0` `sealed_1_3` reads, `0` NIST, `0` simulated spectra).

Removing sibling Exp 2's over-strict `dev04` Murcko scaffold ban (which had deleted benzene, flavone, steroid, indole, and coumarin cores from training) and doubling fragment capacity (`128 -> 256` fragments, `9.97M -> 16.01M` parameters, dual cosine + entropy loss, stepped CE conditioning) closed the standalone gap to `GLACIER v2` while keeping exposure strictly negative (`exposure_did = -0.0125 z` on `train_pos` and `-0.0044 z` on `real_non_e180`).

Blended into `combiner_v2`'s forward-physics `glacier` slot at `alpha = 0.15` (`fiora_u16_entropy`, exact per-molecule mean/std preservation `stdR == 1.0`, `0%` prior shrinkage, `flare_v1` intact, plus direct backfill on `38` GLACIER-absent `[M+Na]+`/`[M+K]+` molecules):

- **Model health & purity:** `model_health.py` **`PASS`** (`min_rel_l2 = 0.0855 >= 0.01`, `0` clamp bounds, every conditioning embedding non-zero grad & trained norm), **`P3 blind = 0.0`**, **`P3 stereo = 0.0`** (`2,000` stereoisomer rows), **`P2 twin swap = PASS`**, **`exposure_did = -0.0125 z [-0.0653, +0.0389]` (`PASS`)**.
- **`S_sel` orthogonal scorecard (`0` `S_conf` reads):** Close-isomer AUCs reach **`0.8637`** on Enveda, **`0.8567`** on Public NP, **`0.7986`** on `methyl_methoxy_position` (`+0.071` over `GLACIER v2`'s `0.728`), **`0.8395`** on `hydroxyl_position` (`+0.040` over `0.799`), and **`0.9627`** on `double_bond_position`. Same-formula `rank_normal` calibrated `fiora_u16_entropy` passes **`gate_stage0.go = True`** (`B_full | native | S = +0.02465 [+0.00938, +0.04178]`, `p = 0.0010`; `B_full | rank_normal | S = +0.03919 [+0.01885, +0.06212]`, `p = 0.0005`; `P1 S_star = +0.00984 [+0.00281, +0.01844]`, `p = 0.0030`; knockoff **`78.1×`** above `q95`).
- **`dev04_cube` nested 5-fold OOF on `0.494` (`w15_0492_anacross`, co-best public board):** Selects positive `alpha` on `5/5` folds (`{0: 0.15, 1: 0.15, 2: 0.15, 3: 0.10, 4: 0.15}`, mean `0.14`) and is positive on every dataset: `enveda_0_4 = +0.00010` (`+0.00308` at fixed `alpha = 0.15`; `twins = +0.00307`), zero-shot `timsbench = +0.01961`, `public_np_0_4 = +0.00107` (`nolib = +0.00617 [+0.00126, +0.01133]`), `gnps_0_4 = +0.00230 [+0.00039, +0.00435]`, and `dev_0_4 = +0.00197 [+0.00009, +0.00389]`.
- **Exact pre-`combiner_v2` `boardsim_ac dev_2_3` (`m7_probes.json`, 10,000-rep cluster bootstrap):**
  - Stacked on **`0.492`** at `alpha = 0.15`: **`+0.001914 [+0.000384, +0.003783]`** (`p = 0.0065`, CI strictly `> 0`; `Class1 +0.00154`, `Class2A +0.00165`, `Class2B +0.00620`, `Class3A +0.00069`; `Class2A` net Top-1 `+0.0017`). At `alpha = 0.25`: `+0.003127 [+0.001073, +0.005412]` (`p = 0.0011`).
  - Stacked on **`0.494`** at `alpha = 0.15`: **`+0.001967 [-0.000071, +0.004369]`** (`p = 0.0296`; **`Class2A +0.00255`**, `Class2A` `H_top1 = 0.0028` vs `G_top1 = 0.0063`, net Top-1 **`+0.0034`**, `Class2B +0.00596`, `Class1 -0.00002`, `Class3A -0.00009`).
- **Live smoke & deployment budget:** 2-molecule `scripts/fast_live_smoke.py` verified bit-exact **`0.0`** OFF parity against `main` (`200/200` rows, `max_abs_diff = 0.0`) and clean ON execution (`12.19s` CPU for 200 shortlist rows, zero peak RSS overhead at `14.33 GB`). Estimated `2× T4` runtime for a 400-molecule board (`~30,000` unique SMILES, `u16`): `~43s` 4-core CPU featurization (`173.1 mols/s` single-core measured) + `~2.0–3.0 min` multi-GPU inference = **`~3.5 min` total** (well inside `< 10 min`).

---

## 2. Hypothesis & Upgrades over Exp 2 (`w18_c2a_fiora_timstof`)

Sibling Exp 2 (`c5e879c4`) proved the pure-PyTorch Edge-GINE + Fragment Competition Transformer architecture was clean and exposure-free, but two self-inflicted handicaps capped its standalone Enveda MRR at `0.3597`:

1. **Standard `IK14`-disjoint pack (`pack_manifest.json`):** Restored `33,753` real molecules sharing `dev04` Murcko scaffolds (benzene, flavone, steroid, indole, coumarin cores) while enforcing `0` `IK14` overlap with all `15,953` canonical banned keys (`dev04` truth keys + `final_slice_t1.txt` + `exclude_keys.txt` + `exclude_alias_keys.txt`), `0` CASMI reads, `0` NIST, and `0` simulated spectra. Pack size: `260,440` unique stereo-free molecules (`247,583` train / `12,857` `IK14`-disjoint val = `4.94%`; `78,806` non-`e180` train molecules) and `1,401,275` cleaned real spectra (`1,388,494` `combined.parquet`, `12,517` `extlib_gapfill_0iso.parquet`, `264` `metasci_clean.parquet`; `355,544` stepped-CE spectra).
2. **Deeper chemistry & capacity (`pipeline/fiora_timstof/`):**
   - Fragment enumerator upgraded from `128 -> 256` fragments (`MAX_FRAGS = 256`), adding `rlen <= 18` 2-bond ring cuts, O(1) bitwise 3-bond ring+acyclic and fused-ring multi-cuts (`frag_type = 4`), `-CO2` carrier (`4` carriers × `5` H-shifts = `20` slots/frag), and `28` parent neutral losses. Oracle `>300 Da` fragment intensity coverage rose from `0.7009` (`v1`) to `0.7968` (`v2`).
   - Model capacity upgraded from `9.97M` to `16,011,781` parameters (`d_model = 352`, `d_frag = 320`, `6` structural + `2` FiLM-conditioned Edge-GINE layers, `3` fused-SDPA Fragment Competition Transformer layers, `8` heads).
   - Dual-metric differentiable `scatter_add` loss: `0.5 * (1 - sqrt_cos) + 0.5 * (1 - spectral_entropy)` (`85%` fragment-only + `15%` full spectrum).
   - Explicit continuous stepped collision energy encoding `(ce_min, ce_mean, ce_max, ce_span, ce_known, ce_kind)`.

---

## 3. Training Curve, Phase-0 Gate & Model Health

Trained on Colab NVIDIA L4 (A100 returned HTTP 503 capacity unavailable; BF16 fused SDPA, `batch_size = 256`, cosine LR `6e-4 -> 6e-6`, strict per-epoch `e180 <= 22%`, reduced to `18%` with `timsTOF`/`QTOF` NP upweighting in epochs 25–30; total ~22.7 CU, VM stopped cleanly).

| Checkpoint | Epoch | Global Step | `val_loss` | `val_cos_frag` | `val_ent_frag` | `val_cos_full` | `min_rel_l2` | `model_health.py` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Phase 0 (`ep06`) | 6 | 16,752 | `0.37653` | `0.63202` | `0.60618` | `0.66797` | `0.0678` | `PASS` |
| **Best (`fiora_timstof_best.pt`)** | **28** | **58,002** | **`0.36109`** | **`0.64670`** | **`0.62292`** | **`0.68206`** | **`0.0855`** | **`PASS`** |
| Last (`fiora_timstof_last.pt`) | 30 | 61,752 | `0.36113` | `0.64663` | `0.62287` | `0.68207` | `0.0855` | `PASS` |

- **Phase-0 Kill-Gate (`phase0_gate_decision.json`):** `ep06` passed immediately (`val_cos_frag = 0.6320` already beat Exp 2's ep30 final `0.6248`; Enveda standalone MRR@25 `0.42282` native / `0.42565` QTOF vs gate `>= 0.42`, TIMS Bench `0.38537` vs `GLACIER v2` `0.29674`, `P3 blind = 0.0`, `P3 stereo = 0.0`).
- **Artifacts (not committed in git; install read-only in main `build/` on merge):**
  - `build/w18b_c2a_fiora_ik14_v2/colab_out/full/fiora_timstof_best.pt` -> install as `$INPUTS/w18b_c2a_fiora_ik14_v2/fiora_timstof_best.pt`
    - Size: `128,246,563` bytes (`122.3 MiB`)
    - SHA-256: `0ac0774d671446f7d07963d0367e0cfb33896ba48224038abafc3d9088ec1112`
  - `build/w18b_c2a_fiora_ik14_v2/colab_out/full/fiora_timstof_last.pt`
    - Size: `128,246,883` bytes
    - SHA-256: `0386c02fdc1d3eea425a4d235e54b951c882a13516d2e97e2a38167e7c1a278e`

---

## 4. Standalone Performance, Complementarity & `S_sel` Scorecard (`eval_full_report.json`)

### 4.1 Standalone MRR@25 on `dev04_cube` Shortlisted Molecules (Epoch 28 `fiora_timstof_best.pt`)

| Dataset (shortlisted mols) | `GLACIER v2` | Exp 2 `u3` | `v2 u3_hybrid` | `v2 u3_entropy` | **`v2 u16_hybrid`** | **`v2 u16_entropy`** | `u3` 75G/25F Naive Blend Gain | `GLACIER` Miss Rescue Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Enveda NP (`166` / `168`)** | `0.54535` | `0.3597` | `0.45537` | `0.44613` | **`0.46121`** | `0.45851` | **`+0.04572`** (`0.5846`) | **`52.4%`** (`54/103`) |
| **TIMS Bench (`17`, zero-shot)** | `0.29674` | `0.3150` | `0.46545` | `0.46506` | **`0.50211`** | `0.46996` | **`+0.08725`** (`0.3840`) | `40.0%` (`6/15`; Top-1 `41.2%` vs `11.8%`) |
| **Public NP (`795` / `843`)** | `0.50014` | `0.3487` | `0.44112` | `0.45332` | `0.48385` | **`0.49075`** | **`+0.02732`** (`0.5029`) | **`47.5%`** (`246/518`) |
| **GNPS timsTOF (`1,963` / `2,330`)** | `0.56831` | `0.3888` | `0.52880` | `0.53848` | `0.53003` | **`0.53829`** | **`+0.01564`** (`0.4974`) | **`49.2%`** (`550/1,118`) |

Multi-spectrum scoring (`u16`, averaging `4.66` spectra/mol on Enveda, `7.21` on Public NP, `4.24` on TIMS Bench) matches `GLACIER v2`'s multi-spectrum access and lifts `FIORA v2` by `+0.0374` on Public NP (`0.4533 -> 0.4908`) and `+0.0367` on TIMS Bench (`0.4655 -> 0.5021`).

### 4.2 `S_sel` Orthogonal Scorecard (`2,052` mols; `0` `S_conf` reads; `0` CASMI reads)

| Signal Variant | `exposure_did` (`train_pos` / `real_non_e180`) | `B_full \| native \| S` (`np_eq`) | `B_full \| rank_normal \| S` (`np_eq`) | `B_full \| native \| S_star` (`P1`) | Knockoff vs `q95` | `1 - R^2_nl` | `gate_stage0.go` |
|---|---|---|---|---|---|---|---|
| `fiora_u3_entropy` | `-0.0139 z` / `-0.0058 z` (`PASS`) | `+0.00808 [-0.00721, +0.02371]` (`p=0.144`) | `+0.02417 [+0.00562, +0.04491]` (`p=0.0080`) | `+0.00409 [-0.00328, +0.01153]` | `26.4×` (`PASS`) | `0.4834` | `False` |
| `fiora_u16_entropy` (raw) | `-0.0125 z` / `-0.0044 z` (`PASS`) | `+0.01588 [-0.00142, +0.03342]` (`p=0.0385`) | `+0.03919 [+0.01885, +0.06212]` (`p=0.0005`) | `+0.00579 [-0.00168, +0.01349]` (`p=0.0650`; `S-S_null p=0.0195`) | `78.1×` (`PASS`) | `0.4852` | `False` (raw skew `+1.21` on `S_sel`, `+1.49` all dev04) |
| **`fiora_u16_entropy_rank_normal`** | **`-0.0120 z` / `-0.0055 z` (`PASS`)** | **`+0.02465 [+0.00938, +0.04178]` (`p=0.0010`)** | **`+0.03919 [+0.01885, +0.06212]` (`p=0.0005`)** | **`+0.00984 [+0.00281, +0.01844]` (`p=0.0030`)** | **`78.1×` (`PASS`)** | `0.4852` | **`True` (11/11 PASS)** |
| **`fiora_u16_hybrid_rank_normal`** | **`-0.0266 z` / `-0.0199 z` (`PASS`)** | **`+0.02040 [+0.00473, +0.03745]` (`p=0.0020`)** | **`+0.03381 [+0.01333, +0.05643]` (`p=0.0010`)** | **`+0.00813 [+0.00132, +0.01613]` (`p=0.0100`)** | **`74.6×` (`PASS`)** | `0.4867` | **`True` (11/11 PASS)** |

**Why raw `u16_entropy` is used in multi-formula `combiner_v2` while `rank_normal` shines on same-formula `S_sel`:** On same-formula `S_sel` candidate sets, `FIORA v2`'s raw similarity distribution is right-skewed (`skew = +1.21` on `S_sel`; `+1.49` across all `dev04` shortlisted rows), so Blom `rank_normal` spreads top isomers cleanly and passes all 11/11 `gate_stage0` checks (`p = 0.0010`). On multi-formula `dev04_cube` shortlists, whole-shortlist `rank_normal` inflates zero-match wrong-formula candidates (`dev04_oof_fiora_u16_entropy_rank_normal.json`), whereas raw `fiora_u16_entropy` preserves cross-formula separation and lets `combiner_v2`'s own built-in rank-calibrated `glacier` slot calibrate top-candidate ordering.

---

## 5. Nested 5-Fold OOF on `dev04_cube` (`noref`, `twins`, `nolib`; `stdR == 1.0`, `0%` Prior Shrinkage)

### 5.1 Primary Configuration: Combined Forward-Physics Slot (`GLACIER v2 + FIORA v2` `fiora_u16_entropy`)

| Base Stack & Mode | OOF `alpha` (Folds `0..4`) | `enveda_0_4` | `timsbench` (zero-shot) | `public_np_0_4` | `gnps_0_4` | `dev_0_4` | `dev_pubchem_only` |
|---|---|---|---|---|---|---|---|
| **`0.494` (`noref`, OOF)** | `{.15,.15,.15,.10,.15}` (`0.14`) | **`+0.00010`** `[-.00882,+.00894]` (`3/2`) | **`+0.01961`** `[-.02941,+.08824]` (`1/1`) | **`+0.00107`** `[-.00386,+.00600]` (`44/27`) | **`+0.00230`** `[+.00039,+.00435]` (`78/45`) | **`+0.00197`** `[+.00009,+.00389]` (`126/75`) | `-0.00043` (`16/14`) |
| **`0.494` (`noref`, fixed `a=0.15`)** | `0.15` | **`+0.00308`** | **`+0.01961`** | **`+0.00072`** | **`+0.00227`** | **`+0.00201`** | — |
| **`0.494` (`twins`, OOF)** | `0.14` | **`+0.00307`** `[-.00050,+.00961]` (`2/1`) | `+0.00000` (`0/0`) | **`+0.00214`** `[-.00130,+.00576]` (`34/17`) | `+0.00099` (`68/43`) | `+0.00138` (`104/61`) | `-0.00290` (`12/13`) |
| **`0.494` (`nolib`, OOF)** | `0.14` | `-0.00024` (`2/2`) | `-0.00980` (`0/1`) | **`+0.00617`** `[+.00126,+.01133]` (`55/20`) | **`+0.00476`** `[+.00254,+.00712]` (`89/46`) | **`+0.00479`** `[+.00280,+.00691]` (`146/69`) | **`+0.00610`** `[+.00220,+.01081]` (`23/10`) |
| **`0.492` (`noref`, OOF)** | `{.15,.15,.15,.15,.15}` (`0.15`) | **`+0.00076`** `[-.00817,+.00945]` (`3/2`) | `-0.00980` (`0/1`)* | **`+0.00350`** `[-.00092,+.00793]` (`49/21`) | **`+0.00377`** `[+.00179,+.00586]` (`88/46`) | **`+0.00348`** `[+.00171,+.00538]` (`140/70`) | **`+0.00728`** `[+.00298,+.01239]` (`25/10`) |
| **`0.492` (`twins`, OOF)** | `0.15` | **`+0.00273`** (`1/1`) | `+0.00000` (`0/0`) | **`+0.00308`** (`37/14`) | **`+0.00179`** `[+.00013,+.00358]` (`67/43`) | **`+0.00215`** `[+.00066,+.00375]` (`105/58`) | **`+0.00270`** `[+.00012,+.00601]` |
| **`0.492` (`nolib`, OOF)** | `0.15` | **`+0.00274`** (`3/2`) | `-0.00980` (`0/1`)* | **`+0.00575`** `[+.00064,+.01102]` (`55/21`) | **`+0.00510`** `[+.00282,+.00753]` (`92/47`) | **`+0.00507`** `[+.00300,+.00729]` (`150/71`) | **`+0.00728`** `[+.00298,+.01239]` |

*\*On `TIMS Bench` (`n = 17`), `0.492` sits at `0.91176` (`15/17` Rank 1); one single-spectrum molecule (`ev-70f7877841ae4d90`) nudges Rank `2 -> 3` (`-0.00980`). On the actual co-best `0.494` stack (`0.88235` base), `FIORA v2` rescues `ev-054ce0e8ddfa13d8` Rank `2 -> 1` (`+0.5000`), yielding net **`+0.01961`** (`0.88235 -> 0.90196`).*

### 5.2 Comparison: Additive Variance-Locked Channel (`fiora_u16_hybrid` ADD on `0.494`)

Additive blending (`dev04_oof_fiora_u16_hybrid.json`, OOF `w = {0.10, 0.10, 0.20, 0.20, 0.10}`) also gained on `dev04_cube` (`0.494` `noref`: `env = +0.00262`, `tims = +0.01961`, `pubnp = +0.00232`, `gnps = +0.00284`, `dev = +0.00279 [+0.00026, +0.00533]`), **but** on `boardsim_ac dev_2_3` additive blending diluted `Class1_twins` (`-0.00232`) and `Class2A_coconut` (`-0.00105`), whereas blending inside `combiner_v2`'s forward-physics `glacier` slot improved `Class2A_coconut` (`+0.00255`), `Class2B_unannot` (`+0.00596`), and kept `Class1_twins` flat/positive (`-0.00002` on `0.494`, `+0.00154` on `0.492`).

---

## 6. Exact Pre-`combiner_v2` `boardsim_ac dev_2_3` (`m7_probes.json`, 10,000-Rep Cluster Bootstrap)

From `eval_exact_fwd_boardsim.py` (`boardsim_exact_fwd_fiora_u16_entropy.json` and `boardsim_exact_fwd_fiora_u16_hybrid.json`, modifying `glacier_v2` directly inside `BoardSimContext` before `combiner_v2`, matching production `stage.py` bit-for-bit; `0` CASMI reads, `sealed_confirm_locked = False`):

| Signal & Arm | `m7_probes` 5-Class Delta `[95% CI]` (`p_le0`) | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `Class3A_1hop` | `Class2A` `H_top1` / `G_top1` / `net` |
|---|---|---:|---:|---:|---:|---|
| **`0.492` + `u16_entropy` `alpha=0.10`** | `+0.001283 [+0.000047, +0.002968]` (`0.0223`) | `+0.00159` | `+0.00140` | `+0.00326` | `+0.00001` | `0.0011 / 0.0011 / +0.0000` |
| **`0.492` + `u16_entropy` `alpha=0.15` (SELECTED)** | **`+0.001914 [+0.000384, +0.003783]` (`0.0065`)** | **`+0.00154`** | **`+0.00165`** | **`+0.00620`** | **`+0.00069`** | **`0.0011 / 0.0028 / +0.0017`** |
| `0.492` + `u16_entropy` `alpha=0.20` | `+0.002821 [+0.001057, +0.004875]` (`0.0013`) | `+0.00145` | `+0.00121` | `+0.01370` | `+0.00075` | `0.0017 / 0.0028 / +0.0011` |
| `0.492` + `u16_entropy` `alpha=0.25` | `+0.003127 [+0.001073, +0.005412]` (`0.0011`) | `+0.00139` | `+0.00205` | `+0.01338` | `+0.00075` | `0.0011 / 0.0034 / +0.0023` |
| **`0.494` + `u16_entropy` `alpha=0.10`** | `+0.001338 [-0.000062, +0.003104]` (`0.0307`) | `-0.00007` | `+0.00220` | `+0.00275` | `-0.00009` | `0.0011 / 0.0040 / +0.0028` |
| **`0.494` + `u16_entropy` `alpha=0.15` (SELECTED)** | **`+0.001967 [-0.000071, +0.004369]` (`0.0296`)** | **`-0.00002`** | **`+0.00255`** | **`+0.00596`** | **`-0.00009`** | **`0.0028 / 0.0063 / +0.0034`** |
| `0.494` + `u16_entropy` `alpha=0.20` | `+0.001145 [-0.001773, +0.004132]` (`0.2195`) | `-0.00114` | `+0.00079` | `+0.00656` | `-0.00009` | `0.0057 / 0.0068 / +0.0011` |
| `0.494` + `u16_entropy` `alpha=0.25` | `-0.000925 [-0.005057, +0.002793]` (`0.6630`) | `-0.00332` | `-0.00285` | `+0.00481` | `+0.00021` | `0.0108 / 0.0063 / -0.0045` |
| `0.492` + `u16_hybrid` `alpha=0.15` | `+0.001970 [+0.000405, +0.003940]` (`0.0070`) | `+0.00154` | `+0.00111` | `+0.00806` | `+0.00079` | `0.0011 / 0.0017 / +0.0006` |
| `0.494` + `u16_hybrid` `alpha=0.15` | `+0.001605 [-0.000042, +0.003492]` (`0.0276`) | `-0.00005` | `+0.00123` | `+0.00750` | `-0.00009` | `0.0023 / 0.0034 / +0.0011` |
| `0.494` + `u16_hybrid` `alpha=0.20` | `+0.002022 [-0.000203, +0.004513]` (`0.0400`) | `-0.00104` | `+0.00185` | `+0.00927` | `-0.00009` | `0.0028 / 0.0057 / +0.0028` |

`alpha = 0.15` (`fiora_u16_entropy`) is the exact OOF-selected consensus optimum across both `0.492` (`5/5` folds `0.15`) and `0.494` (`4/5` folds `0.15`, `1/5` `0.10`), delivering `+0.00191` (`p = 0.0065`) on `0.492` and `+0.00197` (`p = 0.0296`, `Class2A +0.00255`, `G_top1 = 2.25× H_top1`) on `0.494`.

---

## 7. Production Wiring, Tests & Fast Live Smoke

- **Default-OFF options (`pipeline/config.py`, `pipeline/deploy/notebook.py`):**
  - `fiora_v2_checkpoint = None` (`FIORA_V2_CHECKPOINT`)
  - `fiora_v2_weight = 0.0` (`FIORA_V2_WEIGHT`)
  - `fiora_v2_metric = "entropy"` (`FIORA_V2_METRIC`)
  - `fiora_v2_max_spectra = 16` (`FIORA_V2_MAX_SPECTRA`)
- **Runtime integration:** `pipeline/fiora_timstof/prod_scorer.py` + `pipeline/isomer_rank/fusion.py` (`maybe_score_subformula_ranker_for_cv2` + `apply_combiner_v2_and_aprior`, zero lines modified in `pipeline/isomer_rank/stage.py`) blending `FIORA-timsTOF v2` directly into `combiner_v2`'s `glacier` slot before `combiner_v2` runs (`stdR == 1.0`, `0%` prior shrinkage, `ICEBERG` and `flare_v1` intact). Supports deterministic molecule-level multi-GPU sharding on Kaggle `2× T4` (`< 4 min` for 400 molecules).
- **Candidate profiles:** `pipeline/profiles/w18_0500_lse_fiora_v2.json` (primary `0.500` LSE + FIORA v2 `hybrid` `alpha=0.14` submission profile) and `pipeline/profiles/w18b_0494_fiora_v2.json` (`0.494` ablation profile).
- **Kaggle bundling:** `pipeline/deploy/kaggle_upload.py` (`fiora_v2_bundle_files`) automatically bundles `fiora_timstof_best.pt` into the ranker dataset and fails loudly if missing; `notebook.py` resolves it cleanly under `/kaggle/input`.
- **Live smokes:**
  - `fast_live_smoke_0500_lse_fiora_v2.json` (shipped profile `w18_0500_lse_fiora_v2` vs `w18_c2a_full16_lse`, `2` TIMS Bench + `1` Enveda `A_noref`): OFF parity vs `main` **`all_equal = true`** (`200/200` rows, `max_abs_diff = 0.0`); live ON updated `191/200` TIMS rows (`max_abs_diff = 0.394120`) and `100/100` Enveda rows (`max_abs_diff = 0.373275`), `MRR = 1.0`, `rank1_harm_count = 0`, peak RSS `14.47 GB` (zero overhead vs `14.47 GB` base).
  - `fast_live_smoke_summary.json` (`w18b_0494_fiora_v2` vs `w15_0492_anacross`, `2` TIMS Bench `A_noref`): OFF parity **`all_equal = true`** (`max_abs_diff = 0.0`), `MRR = 1.0`, `rank1_harm_count = 0`.

## 8. Reproducibility & Saved Records

- Code: `pipeline/fiora_timstof/{chemistry,model,pack_builder,train,scoring,eval_gpu,colab_run,prod_scorer}.py`, `pipeline/deploy/kaggle_upload.py`, `pipeline/tests/test_fiora_timstof.py`.
- Evaluation scripts: `eval_all.py`, `eval_calibrated.py`, `eval_exact_fwd_boardsim.py`, `eval_lse_fiora_v2.py`, `eval_lse_fiora_oof.py`, `eval_lse_fiora_boardsim.py`, `judge_lse_fiora_hook.py`.
- Records in this folder: `pack_manifest.json`, `phase0_report.json`, `phase0_gate_decision.json`, `train_summary.json`, `fiora_timstof_best.record.json`, `fiora_timstof_last.record.json`, `eval_full_report.json`, `s_sel_scorecard_*.json`, `dev04_oof_*.json`, `boardsim_dev23_*.json`, `boardsim_exact_fwd_*.json`, `eval_lse_fiora_v2.json`, `eval_lse_fiora_oof.json`, `eval_lse_fiora_boardsim.json`, `judge_0500_lse_fiora_v2.json`, `judge_0500_lse_base.json`, `fast_live_smoke_summary.json`, `fast_live_smoke_0500_lse_fiora_v2.json`, `summary.json`.
