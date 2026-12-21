# Wave 8-B: Grounded Enzymatic Fallback (#38) & Stratified Per-ΔF Quota / RetroRules (#40) (`track2_w8b_grounded_fb`)

**Branch:** `exp-w8b-grounded-fb` · **Track:** Track 2 · **Verdict:** **`DROP` on all three parts (`#38`, `#40a`, `#40b`)**  
**Compute spent:** `0.00 CU` (100% CPU, `<= 5` cores, `nice -n 10`) · **CASMI files read:** `0` · **Production code modified:** None (`virtual_np_grounded.py`, `fallback_tier.py`, `local_isomer_reranker.py`, `config.py`, and all shipped stages untouched).

---

## 1. Executive Summary & Verdicts

| Part | Idea | Stage-1 / Grounding Result (`np_0_4` folds `0–4`, Cond B) | Stage-2 Precision (`> max_known_sp + 0.5`) | Isolated Fallback vs `reach_v3_p12` (`np_annotated` ΔNet@25% [95% CI]) | Verdict |
|---|---|---|---|---|---|
| **#38** | `RefParentIndex` + `SIMILE_z` grounded MetaCyc Pickaxe isolated fallback (`15,691` pre-scored pairs) | `27/55` hits (`t50_mc035`), `26/55` (`+SIMILE_z>=2`), `25/55` (`t60_mc035`) | `7h/54d` (`0.115`, **`7.7:1`**) to `6h/39d` (`0.133`, **`6.5:1`**) vs `>= 1:3` (`0.250`) gate | `noref`: **`+0.000243 [+0.000061, +0.000486]`** (`4/0`, `ev +0.000000`, `p1=0`); `twins`: `+0.000122` (`2/0`); `dirs`: `+0/-0` (`INCONCLUSIVE`) | **`DROP`** (`prec < 1:3` AND `ΔNet@25% < +0.0012`) |
| **#40a** | Stratified `top-3/ΔFormula` (`modcos >= 0.38`) parent quota on existing 67 curated SMIRKS (`0` external rules) | **`+37` raw disjoint** (`+6` Enveda incl. **`3/3` cap-dropped `not_generated`**, `+0` TIMS, `+31` Public NP); **`+24` at `!promoted` `K=6`** (`2,923` CPU Stage-2 pairs) | `3h/47d` (`0.060`, **`15.7:1`**); `7h/86d` (`0.075`, `12.3:1`) at `> +0.0` | `sp00`: **`+0.000182 [0.000000, +0.000426]`** (`3/0`, `ev +0.000372`, `p1=0`); `sp_m30`: **`+0.000231 [-0.000044, +0.000544]`** (`7/7`, `ev +0.000239`, `dirs -0.0002` `INCONCLUSIVE`) | **`DROP`** (rescues `3/3` cap-dropped Enveda at Stage 1, but `87.5%` score `<= max_known_sp + 0.5` in Stage 2) |
| **#40b** | Grounded Diameter-6 RetroRules (`rr02-rp2-hs`, `CC-BY-4.0`, `7,049` rules across `300` ΔFs, `modcos >= 0.50`) | **`+6` raw disjoint** (`+2` Enveda, `+0` TIMS, `+4` Public NP), **`0/21` `not_generated` timsTOF** (`1.3–1.5` cands/mol, `Net@25%` rank-4 ceiling `+0.00036`) | Not scored (killed at Stage-1 gate) | Not scored (killed at Stage-1 gate) | **`DROP`** (`0/21 < 4/21` `not_generated` timsTOF kill-test gate) |

**Key unifying finding:** Across all three Track 2 expansion strategies, isolated fallback (`n_admitted_live < 2`, frozen `live` `pool_*` features, `H_top1 == 0.0000`, `place_1 == 0`) eliminates Condition A harm, but **Stage-2 neural discrimination above `max_known_sp + 0.5` remains the binding bottleneck** (`6.5:1–15.7:1` decoy-to-hit ratio on net-new hits vs `< 1:3` needed for meaningful Net@25% lift over `reach_v3_p12`).

*Note on `#19+#22` combination:* As verified on `main/build/`, Stage-2 score caches for `#19` (`exp-w5-mmp-edit-v2`) and `#22` (`exp-w5-formula-rescue`) are not installed on `main/build/`, so `#38` was evaluated cleanly on top of shipped `reach_v3` and `reach_v3_p12`.

---

## 2. Idea #38: `RefParentIndex` + `SIMILE_z` Grounded MetaCyc Pickaxe Isolated Fallback

- **Script & Records:** [`eval_idea38_pickaxe_grounded.py`](eval_idea38_pickaxe_grounded.py), [`run_idea38_judge.py`](run_idea38_judge.py), [`idea38_pickaxe_grounded_report.json`](idea38_pickaxe_grounded_report.json), [`judge_lao_idea38_grounded_fb_noref_dev04.json`](judge_lao_idea38_grounded_fb_noref_dev04.json), [`judge_lao_idea38_grounded_fb_twins_dev04.json`](judge_lao_idea38_grounded_fb_twins_dev04.json), [`judge_dirs_idea38_grounded_fb_vs_p12_condA_dev04.json`](judge_dirs_idea38_grounded_fb_vs_p12_condA_dev04.json).
- **Stage-2 Precision Audit (`np_0_4` folds `0–4`, Condition B, `noref`, `4,843` cands / `55` disjoint hits):**

| Grounding Filter (`noref`) | Total Cands | Disjoint Hits (`ev+tm`) | `> max_known_sp + 0.5` (hits / decoys) | Precision | Decoy:Hit | Passes `>= 1:3`? |
|---|---:|---:|---:|---:|---:|:---:|
| `ungrounded_all` | 4,843 | 55 (9) | 9 / 173 | 0.050 | 19.22:1 | No |
| `has_any_ref_parent` | 4,636 | 54 (8) | 9 / 149 | 0.057 | 16.56:1 | No |
| `t50_mc035` (`Tani>=0.50, modcos>=0.35`) | 1,383 | 27 (4) | 7 / 54 | 0.115 | 7.71:1 | No |
| `t50_mc035_simile2` (`+ SIMILE_z>=2.0`) | 1,354 | 26 (4) | 7 / 54 | 0.115 | 7.71:1 | No |
| `t60_mc035` (`Tani>=0.60, modcos>=0.35`) | 823 | 25 (4) | 6 / 39 | 0.133 | 6.50:1 | No |
| `t60_mc045_simile2` (`+ SIMILE_z>=2.0`) | 708 | 17 (3) | 5 / 36 | 0.122 | 7.20:1 | No |

- **5-Fold OOF Isolated Fallback vs `reach_v3` (`0.16`) & `reach_v3_p12` (`0.12`):**
  - Best config (`fb_t50_mc035_sim2_p12_sp05` & `fb_t50_mc045_sim3_p12_sp00`):
    - `noref` (vs both `v3` and `p12`): `np_annotated` `+0.000243 [+0.000061, +0.000486]` (`4/0`), `enveda_0_4` `+0.000000`, `dev_pubchem_only` `+0.000000`, `H_top1 = 0.0000`, `place_1 = 0`.
    - `twins` (vs both `v3` and `p12`): `np_annotated` `+0.000122 [0.000000, +0.000304]` (`2/0`), `enveda_0_4` `+0.000000`.
  - Official `judge.py`: `lao` `np_annotated Net@25% = +0.0312` (`noref`) / `+0.0311` (`twins`), `H_top1 = 0.0`; `dirs` Condition A vs `reach_v3_p12` = `INCONCLUSIVE` (`+0.0000 [+0.0000, +0.0000]`, `+0/-0` across all 19 slices).
  - **Drop reason:** Both drop thresholds triggered (`prec = 0.115–0.133 < 0.250` AND `ΔNet@25% = +0.000243 < +0.0012`).

---

## 3. Idea #40a: Stratified Per-ΔF Parent-Quota Fix (`top-3/ΔF, modcos >= 0.38`)

- **Scripts & Records:** [`eval_idea40a_stratified_quota.py`](eval_idea40a_stratified_quota.py), [`idea40a_stratified_quota_killtest.json`](idea40a_stratified_quota_killtest.json), [`eval_idea40a_phase2_cpu.py`](eval_idea40a_phase2_cpu.py), [`idea40a_phase2_report.json`](idea40a_phase2_report.json), [`judge_lao_idea40a_fb_noref_dev04.json`](judge_lao_idea40a_fb_noref_dev04.json), [`judge_lao_idea40a_fb_twins_dev04.json`](judge_lao_idea40a_fb_twins_dev04.json), [`judge_dirs_idea40a_fb_vs_p12_condA_dev04.json`](judge_dirs_idea40a_fb_vs_p12_condA_dev04.json).
- **Stage-1 Kill-Test (`dev04` folds `0–4`, Condition B, strict `hide` + `del_map`, `noref` = `twins`):**
  - `strat_k3_mc38` (`top-3/ΔF, modcos >= 0.38`): **`+37` raw disjoint `np_0_4` hits** (`+6` Enveda rescuing **all `3/3` cap-dropped `not_generated` answers** `ev-95a99864c8e50194`, `ev-b72668f097fc8f4d`, `ev-d7c8273e4158e8ad`; `+0` TIMS; `+31` Public NP).
  - Stage-1 `FLARE v2 + ens4` prefilter survival (`noref`):
    - `K=4`: `+25` hits (`+2` Enveda, `+23` Public NP; `2,460` uncached pairs)
    - `K=6`: `+27` hits (`+3` Enveda, `+24` Public NP; `3,602` uncached pairs)
    - `K=8`: `+30` hits (`+4` Enveda incl. `2/3` cap-dropped `not_generated`, `+26` Public NP; `4,673` uncached pairs; `np_0_4` rank-4 ceiling `+0.00182`, `enveda_0_4` `+0.00149`).
  - `strat_k3_mc30` (`modcos >= 0.30`): `+43` raw (`+7` Enveda, `3/18` `not_generated`, `+36` Public NP). `strat_k5_mc38`: `+39` raw (`+6` Enveda, `+1` TIMS, `+32` Public NP).
- **Phase 2 0-CU CPU Stage-2 Scoring & Isolated Fallback LAO (`2,923` uncached `!promoted` `K=6` pairs scored via `colab_batch_score.py --mode local`, `wave_d_s4_t1a` 9-checkpoint provenance, `0` failed, `0` unsimulable):**
  - Stage-2 precision on the `+24` surviving `np_0_4` hits (`3,012` cands): `3h/47d` (`prec = 0.060`, **`15.67:1`**) above `max_known_sp + 0.5`; `7h/86d` (`prec = 0.075`, **`12.29:1`**) above `max_known_sp + 0.0`.
  - Isolated fallback 5-fold OOF vs `reach_v3_p12` (`noref` / `twins`, `H_top1 = 0.0000`, `place_1 = 0`):
    - `fb_40a_p12_sp00`: `np_annotated` `+0.000182 [0.000000, +0.000426]` (`3/0`), `enveda_0_4` `+0.000372` (`1/0`), `np_cho` `+0.000262`.
    - `fb_40a_p12_sp_m30`: `np_annotated` `+0.000231 [-0.000044, +0.000544]` (`7/7`, `twins +0.000240`), `enveda_0_4` `+0.000239` (`1/2`), `HitB@25 0.4767 -> 0.4835`.
    - Official `judge.py dirs` Condition A vs `reach_v3_p12`: `INCONCLUSIVE` (`np_0_4 noref -0.0002 [-0.0003, -0.0000]`, `+0/-5`, `H_top1 = 0.0000`).
  - **Drop reason:** Despite confirming the Stage-1 parent-cap diagnosis (`3/3` cap-dropped Enveda + `+31` Public NP rescued), Stage-2 precision is `15.7:1` above `max_known_sp + 0.5` and isolated fallback OOF gain is only `+0.00018–+0.00023` (`5–6×` below `+0.0012` gate).

---

## 4. Idea #40b: Grounded Diameter-6 RetroRules (`rr02-rp2-hs`, `CC-BY-4.0`)

- **Provenance:** [`PROVENANCE_RETRORULES.json`](PROVENANCE_RETRORULES.json) (`brsynth/RRParser` `2.7.4` @ `617cdf901ace8929d0d87d10564515bba92fe6e3`, `MIT`; Zenodo `5828017` `retrorules_rr02_rp2_hs.tar.gz`, `CC-BY-4.0`, SHA-256 `4e4ed15c6980e4a24f7c908d8b0284df47b4d060a1445b93bbf225ddabe732ec`, zero NIST).
- **Script & Record:** [`eval_idea40b_retrorules.py`](eval_idea40b_retrorules.py), [`idea40b_retrorules_killtest.json`](idea40b_retrorules_killtest.json).
- **Stage-1 Kill-Test (`7,049` unique d=6 1-to-1 rules across `300` ΔFormulas, `RefParentIndex modcos >= 0.50`, `noref` & `twins`):**
  - `enveda_0_4`: `+2` disjoint raw hits, **`0/18` `not_generated`**, `260` net-new (`1.5/mol`).
  - `timsbench`: `+0` disjoint raw hits, **`0/3` `not_generated`**, `2` net-new (`0.1/mol`).
  - `public_np_0_4`: `+4` disjoint raw hits, `1,063` net-new (`1.3/mol`).
  - Total `np_0_4`: `+6` disjoint raw hits (**`0/21` `not_generated` timsTOF**, rank-4 `Net@25%` ceiling `+0.00036`).
- **Drop reason:** Fails `< 4/21` `not_generated` timsTOF kill-test gate (`0/21`) — diameter-6 atom-environment SMARTS are too specific for novel natural-product scaffolds.

---

## 5. Proposed `graveyard.jsonl` Lines (for Integrator)

```json
{"id":"w8b-pickaxe-grounded-fb-03dec","date":"2026-12-03","track":"track2","idea":"Idea #38: RefParentIndex-grounded + SIMILE-aligned MetaCyc Pickaxe isolated fallback tier (n_admitted_live<2, frozen live specialist/features) on top of Reach v3 / v3_p12","verdict":"DROP","evidence":"0-CU eval on 15,691 pre-scored dev04 Pickaxe pairs (hide_noref/hide_twins + Cond B del_map): RefParentIndex grounding (Tani>=0.50/0.60, modcos>=0.35) + deterministic SIMILE_z improved >max_known_sp+0.5 precision from 19.2:1 (0.050) to 6.5:1-7.7:1 (0.115-0.133, still < 1:3 gate), leaving only 6-7 grounded hits above max_known_sp+0.5; isolated fallback 5-fold OOF vs reach_v3_p12 gave np_annotated +0.000243 [+0.000061,+0.000486] (4/0, enveda +0.000000, twins +0.000122, H_top1=0.0, judge.py dirs +0/-0 INCONCLUSIVE), 5x below +0.0012 gate","why_failed":"Even after RefParentIndex + SIMILE_z grounding and zero-displacement isolated fallback, Pickaxe's net-new hits rarely beat max_known_sp+0.5 in Stage 2 (6-7 hits vs 39-54 decoys), capping Net@25% lift at +0.00024","rule":"Close MetaCyc Pickaxe virtual-index expansion on top of Reach v3_p12: spectral grounding removes harm but cannot lift Stage-2 precision above 1:3 or Net@25% above +0.0003","ref":"pipeline/results/track2_w8b_grounded_fb/README.md"}
{"id":"w8b-stratified-quota-retrorules-03dec","date":"2026-12-03","track":"track2","idea":"Idea #40: Stratified per-ΔFormula parent quota (top-3/ΔF, modcos>=0.38 on 67 curated SMIRKS, #40a) + grounded diameter-6 RetroRules (rr02-rp2-hs CC-BY-4.0, modcos>=0.50, #40b) on top of Reach v3 / v3_p12","verdict":"DROP","evidence":"0-CU CPU kill-test + Phase 2 (0 CASMI): #40b RetroRules d=6 rescued 0/21 not_generated timsTOF (+6 raw np_0_4 disjoint, 1.3-1.5 cands/mol, rank-4 ceiling +0.00036) -> killed at Stage 1. #40a rescued +37 raw disjoint np_0_4 hits (+6 Enveda incl. all 3/3 cap-dropped not_generated answers, +31 Public NP; +24 at !promoted K=6, 2,923 CPU Stage-2 pairs scored via colab_batch_score --mode local), but Stage-2 precision above max_known_sp+0.5 was 15.7:1 (3h/47d, 0.060; 12.3:1 at >+0.0) and isolated fallback 5-fold OOF vs reach_v3_p12 gave np_annotated +0.000182 [0.0,+0.000426] (3/0, sp00) / +0.000231 [-0.000044,+0.000544] (7/7, sp_m30, dirs -0.0002 INCONCLUSIVE, H_top1=0.0)","why_failed":"Diameter-6 RetroRules are too specific for novel NP scaffolds; stratified per-ΔF quota rescues real lower-modcos (0.38-0.50) parent hits at Stage 1, but 87.5% (21/24) score below max_known_sp+0.5 in Stage 2, limiting isolated fallback gain to +0.0002","rule":"Do not expand 1-step VNG parent pools below modcos 0.50 or add diameter-6 RetroRules for Reach v3_p12 fallback until Stage-2 neural discrimination on novel isomers improves","ref":"pipeline/results/track2_w8b_grounded_fb/README.md"}
```
