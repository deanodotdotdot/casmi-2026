# Wave 8 W8-C — Track 1A Library Promotion & Cross-Instrument Guards (Ideas #44, #43, #45)

**Verdict:** **DROP** (all three ideas: `#44`, `#43`, and `#45` fail their incremental gates on top of `wave_d_s4_t1a_v2` on `dev04`). Production files (`pipeline/isomer_rank/library_match.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/config.py`) remain untouched.
**Compute:** `0` GPU CUs (CPU only, `<= 4` threads under `nice -n 10`). **CASMI reads:** `0`.

---

## Executive Summary

All three ideas were evaluated incrementally on top of **`wave_d_s4_t1a_v2`** (`library_cutoff=0.75, library_light_cutoff=0.80 <=350 Da, min_matched=4, min_linear_cosine=0.50, polarity_blend=0.75, e180 high_gate=0.90`) using strict 5-fold OOF selection, 10,000-rep paired bootstrap CIs, matched negative controls, and official `judge.py cube --tier dev04` records against `wave_d_s4_t1a`.

| Idea | Hypothesis | Primary Incremental Metric vs `wave_d_s4_t1a_v2` (5-fold OOF / Kill-Test) | Gate / Control Outcome | Verdict |
|---|---|---|---|---|
| **#44** | Shared-query-spectrum pairwise comparison & zero-prior `sp_plus_f` near-tie ordering strictly inside `promoted == True` | `np_0_4 has_ref_twins` OOF **`+0.0002 [-0.0025, +0.0029]`** (`+4/-3`); `enveda_0_4 twins` **`-0.0030 [-0.0119, +0.0060]`**; `dev_0_4 has_ref_twins` **`-0.0005 [-0.0021, +0.0011]`** (`noref` invariant `+0.0000`) | Fails `< +0.0015` drop threshold; shared-spectrum alone hurts (`-0.0026` `np_hrt`, `-0.0050` `enveda_tw`) | **DROP** |
| **#43** | `MetaPhoenix` `0.01 Da` corpus ion-entropy / IDF peak weighting (zero peak dropping) + per-`(mass_bin, peak_count)` cutoffs inside hard `S5` | IDF dual-metric guard OOF: `np_0_4 noref` **`+0.0055 [+0.0027, +0.0087]`**, `np_0_4 twins` **`-0.0027 [-0.0071, +0.0014]`**, `np_0_4 has_ref_twins` **`-0.0030 [-0.0081, +0.0016]`**, `dev_0_4 twins` **`-0.0023 [-0.0042, -0.0004]`**. Sparse-query cutoffs: max `np_0_4 noref +0.0017` | Beats random-weight control (`+0.0047` on `np_nr`), **but fails OOF `twins` (`-0.0027 < -0.0015`) & `has_ref_twins` (`-0.0030 < -0.0020`) and is Pareto-dominated by simple unweighted cutoff raising (`0.79`: `np_nr +0.0069, np_tw -0.0015, dev_tw +0.0002`)** | **DROP** |
| **#45** | Leak-free cross-instrument contrastive `Spec2Vec` (`peak@0.1Da` + `loss@0.1Da` SVD + InfoNCE/hard-impostor MLP) dual-gate rescue | Offline `phase1_pairs` test `net`: **`0.6645`** vs `0.5003` identity (`+0.1642`, beats `keep_shared_0.4` `+0.0216`). **On `dev04`:** catastrophic `noref` collapse across every threshold (`np_0_4 noref` **`-0.0125` to `-0.0654`**), while `enveda_0_4 twins` gains **`+0.0000` to `+0.0006`** | Fails `np_0_4 noref >= +0.0020` by `> 140 bps`; rescued `enveda_0_4 twins` answers were already rank 1 by `wave_d_s4` | **DROP** |

---

## 1. Idea #44 — Shared-Query-Spectrum Pairwise Comparison & Zero-Prior `sp_plus_f` Near-Tie Ordering Inside `promoted == True`

- **Script & record:** [idea44_killtest.py](idea44_killtest.py), [idea44_killtest.json](idea44_killtest.json), official [judge_cube_dev04_idea44_vs_t1a.json](judge_cube_dev04_idea44_vs_t1a.json).
- **Diagnostic on `dev04` under `wave_d_s4_t1a_v2`:**
  - `twins`: `259` multi-promoted molecules (`n_promoted >= 2`), `145` have an answer inside `promoted == True`, only **`49`** have the promoted answer at rank `>= 2` (`28` with differing query-spectrum sets, `21` where shared-spectrum mean flips top-1).
  - `noref`: `147` multi-promoted molecules, `0` with an answer promoted (`noref` is mathematically `100%` invariant to intra-promoted reordering).
- **Why shared-query-spectrum pairwise comparison failed:** Under `t1a_v2`'s `fragment_max` + `polarity_blend=0.75`, `max` across query spectra already avoids the legacy mean bug. Restricting pairwise comparisons to `Q_shared` throws away a candidate's best-matched spectrum whenever a rival promoted isomer lacks a reference for that adduct/spectrum:
  - `shared_mean_only` vs `t1a_v2`: `np_0_4 has_ref_twins = -0.0026`, `enveda_0_4 twins = -0.0050`, `dev_0_4 has_ref_twins = -0.0008`.
  - `shared_max_only` vs `t1a_v2`: `np_0_4 has_ref_twins = -0.0012`, `enveda_0_4 twins = -0.0060`, `dev_0_4 has_ref_twins = -0.0006`.
- **Strict 5-fold OOF (sweeping `delta in {0.03, 0.05, 0.06, 0.08}` and `alpha` with zero-prior `sp_plus_f = tot - prior`) vs `wave_d_s4_t1a_v2`:**
  - `np_0_4 has_ref_twins` (`n=916`): `0.8134 -> 0.8136`, **`+0.0002 [-0.0025, +0.0029]`** (`+4/-3`) — fails `< +0.0015`.
  - `np_0_4 twins` (`n=1029`): `0.7843 -> 0.7844`, **`+0.0002 [-0.0023, +0.0026]`** (`+4/-3`).
  - `enveda_0_4 twins` (`n=168`): `0.9283 -> 0.9253`, **`-0.0030 [-0.0119, +0.0060]`** (`+1/-2`).
  - `dev_0_4 has_ref_twins` (`n=2001`): `0.8713 -> 0.8708`, **`-0.0005 [-0.0021, +0.0011]`** (`+5/-7`).
  - `np_0_4 noref` / `enveda_0_4 noref`: **`+0.0000 [+0.0000, +0.0000]`** (exact invariance).
- **Official `judge.py cube --tier dev04` (best in-sample `pair_spf_d0.03_a0.02` on `t1a_v2` vs `wave_d_s4_t1a`):**
  - `noref`: `np_0_4 +0.0128 [+0.0085, +0.0176]`, `enveda_0_4 +0.0215 [+0.0075, +0.0382]`, `enveda_light_le348 +0.0433`, `timsbench +0.0000`, `np_cho +0.0135`, `np_chno +0.0126`, `np_both_polarities +0.0153`, `dev_pubchem_only +0.0010` (identical to `t1a_v2`).
  - `twins`: `np_0_4 +0.0015 [-0.0038, +0.0069]`, `enveda_0_4 -0.0006 [-0.0095, +0.0083]`, `dev_0_4 -0.0015 [-0.0037, +0.0007]` (in-sample `+0.0021` over `t1a_v2` on `np_0_4` collapses to `+0.0002` OOF).

---

## 2. Idea #43 — `MetaPhoenix` Corpus Ion-Entropy Weighting & Per-`(mass_bin, peak_count)` Cutoffs

- **Scripts & records:** [idea43_killtest.py](idea43_killtest.py), [idea43_killtest.json](idea43_killtest.json), [idea43_refined_killtest.py](idea43_refined_killtest.py), [idea43_refined_killtest.json](idea43_refined_killtest.json), [idea43_oof_check.py](idea43_oof_check.py), [idea43_oof_check.json](idea43_oof_check.json), official [judge_cube_dev04_idea43_idf_vs_t1a.json](judge_cube_dev04_idea43_idf_vs_t1a.json) and [judge_cube_dev04_idea43_rand_vs_t1a.json](judge_cube_dev04_idea43_rand_vs_t1a.json).
- **Leak-free corpus statistics (`build/isomer_rank/reference/`, excluding all `300,879` `dev04` `hide_noref` spectra):** `1,923,242` allowed spectra, `109,804` occupied `0.01 Da` fragment bins. Top promiscuous ions confirmed: `77.04` (`22.9%`), `91.05` (`18.4%`), `80.05` (`16.2%`), `79.05` (`14.8%`), `65.04` (`13.3%`), `105.07` (`12.2%`).
- **Part A (IDF peak weighting vs random-weight control vs unweighted cutoff-raising control, all on `t1a_v2`):**
  - Direct symmetric IDF weighting (`gamma in {0.25..2.0}`, zero peak dropping) beats matched random-weight controls on `noref` (`idf_g1.00_sym`: `np_0_4 noref +0.0041` vs random `-0.0012/-0.0003`), but harms `twins` (`-0.0017` at `g=1.0`, `-0.0060` at `g=2.0`).
  - Dual-metric IDF-entropy guard (`t1a_v2` AND `idf_weighted_entropy >= floor`) beats matched random-weight control by `+0.0047` on `np_0_4 noref` (`idf_g2.00_f0.75`: `+0.0060` vs random `+0.0013`), **but:**
    1. **Strict 5-fold OOF vs `wave_d_s4_t1a_v2` fails the `twins` and `has_ref_twins` guards:**
       - `np_0_4 noref`: `0.7153 -> 0.7208`, **`+0.0055 [+0.0027, +0.0087]`** (`+17/-0`)
       - `np_0_4 twins`: `0.7843 -> 0.7816`, **`-0.0027 [-0.0071, +0.0014]`** (`+8/-10`, **fails `< -0.0015`**)
       - `np_0_4 has_ref_twins`: `0.8134 -> 0.8104`, **`-0.0030 [-0.0081, +0.0016]`** (`+8/-10`, **fails `< -0.0020`**)
       - `dev_0_4 twins`: `0.6900 -> 0.6877`, **`-0.0023 [-0.0042, -0.0004]`** (statistically significant harm)
    2. **Pareto-dominated by simple unweighted cutoff raising:** Raising `t1a_v2`'s unweighted cutoff to `0.79` achieves `np_0_4 noref +0.0069`, `enveda_0_4 noref +0.0122`, `np_0_4 twins -0.0015`, `dev_0_4 twins +0.0002` — strictly dominating `idf_g2.00_f0.76` (`np_nr +0.0067, env_nr +0.0074, np_tw -0.0015, dev_tw -0.0013`) with zero corpus lookup table.
- **Official `judge.py cube --tier dev04` (`idf_g2.00_f0.75` vs `wave_d_s4_t1a`):**
  - `noref`: `np_0_4 +0.0188 [+0.0136, +0.0247]`, `enveda_0_4 +0.0290 [+0.0126, +0.0477]`, `enveda_light_le348 +0.0433`, `timsbench +0.0000`, `np_cho +0.0201`, `np_chno +0.0181`, `np_both_polarities +0.0215`, `dev_pubchem_only +0.0033`.
  - `twins`: `np_0_4 -0.0027 [-0.0091, +0.0035]`, `enveda_0_4 -0.0036 [-0.0149, +0.0060]`, `dev_0_4 -0.0031 [-0.0058, -0.0005]` (vs random control `np_0_4 noref +0.0142`, `twins -0.0023`).
- **Part B (Per-`(mass_bin, peak_count)` sparse-query cutoffs):** `t1a_v2` (`min_matched=4, light_cutoff=0.80, min_linear_cosine=0.50`) already eliminated sparse-query FPs (`5` `noref` FPs at `peaks <= 6`, `29` at `7–12`, vs `598` at `> 25`). Sweeping `sparse_p in {6..15}` and `cut in {0.80..0.90}` yielded at most `np_0_4 noref = +0.0017` (`< +0.0050`).

---

## 3. Idea #45 — Leak-Free Cross-Instrument Contrastive `Spec2Vec` Dual-Gate

- **Script & record:** [idea45_killtest.py](idea45_killtest.py), [idea45_killtest.json](idea45_killtest.json).
- **Leak-free setup:** Excluded all `15,330` banned keys from `collect_banned_keys()` (`final_slice_t1`, `exclude_keys`, `exclude_alias_keys`, all `12,007` `dev04` truth keys) plus all `val`/`test` pair keys. Fitted `TruncatedSVD(128)` over `150,000` leak-free corpus spectra (`14,402` `peak@0.1Da` + `loss@0.1Da` tokens, explained variance `0.2509`) and trained a 2-layer residual contrastive projection head on `35,278` cross-instrument pairs (`2,115` train groups, `34,015` with hard same-precursor isomer negatives; health: `loss 1.3403 -> 0.3322`, `logit_scale=26.15` well inside `[1, 50]`, `min_rel_l2=0.0934 >= 0.01`).
- **Kill-test #1 (offline cross-instrument pair study, `478` held-out test groups):**
  - `identity` (entropy `>= 0.75`): `val net = 0.4746`, `test net = 0.5003` (`true_ge_cut = 0.5010`, `imp_ge_cut = 0.0033`).
  - Best dual-gate (`dual_ent0.50_con0.75`): `val net = 0.6690`, **`test net = 0.6645` (`+0.1642` over identity!)**, `true_ge_cut = 0.6737`, `imp_ge_cut = 0.0139`.
- **Kill-test #2 (`dev04` cube on top of `wave_d_s4_t1a_v2`) — CATASTROPHIC `noref` COLLAPSE:**
  - Across every `(tau_ent, tau_s2v)` cell in `[0.50..0.65] x [0.80..0.94]`:
    - Strictest (`s2v_e0.65_c0.94`): `enveda_lift = 0`, `np_0_4 noref = -0.0125`, `dev_0_4 noref = -0.0038`.
    - Best `twins` (`s2v_e0.50_c0.88`): `np_0_4 twins = +0.0129`, `enveda_lift = 2`, `enveda_0_4 twins = +0.0000` (already rank 1 by `wave_d_s4`), **`np_0_4 noref = -0.0370`**, **`dev_0_4 noref = -0.0115`**.
    - Broadest (`s2v_e0.50_c0.80`): `enveda_lift = 17`, `enveda_0_4 twins = +0.0006`, **`np_0_4 noref = -0.0654`**, **`enveda_0_4 noref = -0.0392`**.
  - **Root cause:** Structural isomers share peak/neutral-loss co-occurrence subspaces. A `~1.4%` per-impostor FP rate on `<= 10` random impostors in `phase1_pairs` explodes when evaluated against `50–100+` real structural isomer candidates in `dev04 noref`, where the true molecule is hidden.

---

## Proposed `graveyard.jsonl` Entries (for integrator)

```json
{"id": "w8c-intra-promoted-neartie-03dec", "date": "2026-12-03", "track": "track1", "idea": "#44", "verdict": "DROP", "reason": "Shared-query-spectrum pairwise comparison hurts twins under t1a_v2 fragment_max (-0.0026 np_0_4 has_ref_twins, -0.0050 enveda_0_4 twins); zero-prior sp_plus_f near-tie ordering strictly inside promoted==True gives +0.0002 [-0.0025, +0.0029] 5-fold OOF on np_0_4 has_ref_twins (< +0.0015 gate), -0.0030 enveda_0_4 twins, -0.0005 dev_0_4 has_ref_twins (only 49/3370 dev04 twins molecules have a promoted answer at rank >= 2).", "record": "pipeline/results/track1a_w8c_lib_guards/README.md"}
{"id": "w8c-metaphoenix-idf-03dec", "date": "2026-12-03", "track": "track1", "idea": "#43", "verdict": "DROP", "reason": "Leak-free 0.01 Da corpus IDF/ion-entropy peak weighting (zero peak dropping) beats matched random-weight control (+0.0047 on np_0_4 noref), but fails strict 5-fold OOF twins (-0.0027 < -0.0015), fails has_ref_twins (-0.0030 < -0.0020), significantly harms dev_0_4 twins (-0.0023 [-0.0042, -0.0004]), and is Pareto-dominated by raising t1a_v2 unweighted cutoff to 0.79 (np_nr +0.0069, np_tw -0.0015, dev_tw +0.0002). Per-(mass_bin, peak_count) sparse-query cutoffs give <= +0.0017 np_0_4 noref.", "record": "pipeline/results/track1a_w8c_lib_guards/README.md"}
{"id": "w8c-contrastive-spec2vec-dualgate-03dec", "date": "2026-12-03", "track": "track1", "idea": "#45", "verdict": "DROP", "reason": "Leak-free peak+loss SVD Spec2Vec + contrastive projection head lifts offline phase1_pairs test net from 0.5003 to 0.6645 (+0.1642), but causes severe dev04 noref collapse (-0.0125 to -0.0654 np_0_4 noref across every threshold) because structural isomers share co-occurrence subspaces; rescued enveda_0_4 twins answers were already rank 1 by wave_d_s4 (enveda_0_4 twins +0.0000 to +0.0006).", "record": "pipeline/results/track1a_w8c_lib_guards/README.md"}
```
