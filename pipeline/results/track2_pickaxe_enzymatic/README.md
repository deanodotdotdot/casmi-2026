# Wave 7 Idea #33: Offline Pickaxe (`MINE-Database`, MIT) MetaCyc Enzymatic Virtual Formula Index (`track2_pickaxe_enzymatic`)

**Branch:** `exp-w7a-pickaxe` · **Track:** Track 2 · **Verdict:** **`DROP` (Passed Stage-1 kill-test with `+55` disjoint `np_0_4` hits, failed Phase 2 LAO gate vs Reach v3 due to 15:1–24:1 ungrounded Stage-2 neural decoy-to-hit ratio)**  
**Compute spent:** `1.04 CU` (`2` Colab shards: `shard_0` T4 + `shard_1` A100, `15,691` Stage-2 pairs, `0` failed, `0` unsimulable) · **CASMI files read:** `0` · **Production code modified:** None (`pipeline/config.py` and all shipped stages untouched).

---

## 1. Executive Summary & Decision

- **Stage-1 Kill-Test (`0 CU`, `stage1_prefilter_top20.json`): `PASS`.** Top-20 `MINE-Database` (`@ 25acc1c8`, `MIT`, zero NIST) 1-step MetaCyc enzymatic expansion (`±60 Da`, `NP_Score >= 0.5`, PAINS-clean, VF2 `max_matches=64`) achieved **`10/18 (55.6%)`** raw exact IK14 recall on `a2_18` (`11/21 = 52.4%` on `prof_21`, 100% `!promoted`, median `233.5` decoys/formula) and **`5/18 (27.8%)`** surviving `FLARE v2 + ens4 (+ 0.5*seed_tani_max)` at `K = 4` & `K = 6` (`4/18` at `K = 1`).
- **`dev04` Stage-1 Pool (`dev04_stage1_folds04.json`, `K <= 6`, `!promoted` only, folds `0–4`):** Added **`+55` disjoint Condition B Top-6 hits** on `np_0_4` (`+7` Enveda, `+2` TIMS Bench, `+46` Public NP; `+5.34%` absolute Stage-1 recall jump on top of Reach v3 `live`) and **`+21`** on `gnps_timstof_stress` (`+76` total `noref`, `+45` `twins`; `0` hits on `external_check`), requiring `15,691` net-new Stage-2 pairs (`1.04 CU` on Colab).
- **Phase 2 Strict 5-Fold Nested OOF Evaluation vs Reach v3 (`phase2_report.json`): `DROP`.**
  - Despite lifting Condition B Hit@25 (`+0.0049` at `K=4`, `+0.0155` at `K=6` on `np_0_4`), **every Pickaxe variant regressed `np_annotated` Net@25% against Reach v3 (`live_v1_nested_t3t2`, `+0.0289`)**:
    - **`pickaxe_k4` vs Reach v3 (`noref`):** `np_annotated` **`-0.0013 [-0.0021, -0.0006]`** (`23` better / `65` worse), `enveda_0_4` **`-0.0034 [-0.0054, -0.0015]`** (`3 / 20`), `np_cho` `-0.0012 [-0.0019, -0.0004]`, `timsbench` `+0.0019`, `dev_pubchem_only` `+0.0003`, `dirs = INCONCLUSIVE`.
    - **`pickaxe_k6` vs Reach v3 (`noref`):** `np_annotated` **`-0.0042 [-0.0053, -0.0031]`** (`28 / 151`), `enveda_0_4` **`-0.0076 [-0.0106, -0.0049]`** (`3 / 36`), **`dirs = DROP`** (lost nested tiers on `5/5` folds).
    - **Fixed `live`-OOF specialist + shipped Reach v3 policy (`K = 1, 2, 4, 6`, zero training dilution):** all negative (`np_annotated = -0.0003` to `-0.0005`, `enveda_0_4 = -0.0007` to `-0.0014`, `0/5` better/worse on Enveda).
- **Proven Root Cause (Stage-2 `sp_plus_f - max_known_sp` Separation Audit):**
  - Across the `+55` `np_0_4` folds `0–4` disjoint Pickaxe hits vs `4,788` Pickaxe decoys:
    - Only **`14 / 55` (`25.5%`)** hits beat `max_known_sp` (`> 0`, median `-0.275`) vs **`330 / 4,788`** decoys (**`24:1` decoy-to-hit ratio**).
    - Only **`7 / 55` (`12.7%`)** hits beat `max_known_sp + 1.0` vs **`102 / 4,788`** decoys (**`15:1` decoy-to-hit ratio**).
    - On `enveda_0_4 + timsbench` (`9` disjoint hits), only **`1 / 9`** (`ev-bd5acfebb60c7c15`, `+1.300`) beats `max_known_sp`; the other `8 / 9` score below the best known isomer (`-0.001` to `-3.876`).
  - Without spectral parent grounding (`modcos` to a measured reference spectrum), ungrounded enzymatic candidates dilute the `LocalIsomerSpecialist` (`NP AP` drops `0.7253 -> 0.6980`), shift pool-relative features (`pool_size`, `sp_minus_pool_max`), and displace higher-precision grounded `live` candidates.

---

## 2. Phase 2 Paired Results vs Reach v3 (`live_v1_nested_t3t2`, `dev04`, 10,000-Bootstrap 95% CI)

Records: [`phase2_report.json`](phase2_report.json), [`score_cache_manifest.json`](score_cache_manifest.json), `judge_lao_*_dev04.json`, `judge_dirs_*_condA_dev04.json`.

| Variant (`noref`, 5-fold nested OOF) | `np_annotated` Net@25% (`Δ` vs v3 [95% CI], `b/w`) | `enveda_0_4` (`Δ` vs v3 [95% CI]) | `timsbench` | `np_cho` | `dev_pubchem_only` | `judge.py lao` / `dirs` |
|---|---:|---:|---:|---:|---:|---|
| **`reach_v3_live` (baseline)** | `+0.0289` (ref) | `+0.0413` (ref) | `+0.0281` | `+0.0264` | `+0.0075` | `KEEP` / `INCONCLUSIVE` |
| **`pickaxe_k4` (`live + Pickaxe K<=4`)** | `+0.0276` (`-0.0013 [-0.0021, -0.0006]`, `23/65`) | `+0.0379` (`-0.0034 [-0.0054, -0.0015]`) | `+0.0300` | `+0.0252` | `+0.0078` | `KEEP` / `INCONCLUSIVE` |
| **`pickaxe_k6` (`live + Pickaxe K<=6`)** | `+0.0247` (`-0.0042 [-0.0053, -0.0031]`, `28/151`) | `+0.0337` (`-0.0076 [-0.0106, -0.0049]`) | `+0.0262` | `+0.0232` | `+0.0081` | `KEEP` / **`DROP`** |

`twins` matches `noref` to `<= 0.0001` (`pickaxe_k6` `np_annotated = -0.0042 [-0.0052, -0.0032]`, `enveda_0_4 = -0.0076 [-0.0106, -0.0049]`). `H_top1 = 0.0000` on every slice and variant.

---

## 3. Provenance, Anti-Leakage & Pre-Run Review Fixes (`W1–W5`)

- **Upstream (`MIT`, zero NIST):** `tyo-nu/MINE-Database` `@ 25acc1c835797d5ae741f7609086c3f75c5df04c` (`metacyc_generalized_rules.tsv` SHA-256 `61d9f173...`, `metacyc_coreactants.tsv` `7084d256...`, `metacyc21_coverage.tsv` `1c8a9575...`, `LICENSE` `480011ba...`, `PROVENANCE.json`).
- **Pre-run review (`#52`, Opus 5.5): `VERDICT: PASS`.** All 5 non-blocking warnings `W1–W5` were fixed and unit-tested (`9/9` in `pipeline/tests/test_pickaxe_virtual_index.py` on `origin/exp-w7a-pickaxe`): fail-closed `load_excluded_keys` + `load_default_excluded_keys` (`>6,000` keys including `exclude_alias_keys.txt` and `identity.load_protected`), deterministic `expand_formula_deterministic`, folds `0–4` hit verification (`dev04_stage1_folds04.json`), upstream MIT `LICENSE` + `PROVENANCE.json`, and fail-closed VF2 exception handling.

---

## 4. Proposed `graveyard.jsonl` Line (for Integrator)

```json
{"id":"w7a-pickaxe-enzymatic-03dec","date":"2026-12-03","track":"track2","idea":"Offline 1-step Top-20 MetaCyc Pickaxe enzymatic COCONUT 2.0 virtual formula index (+-60 Da, NP>=0.5, PAINS-clean, Stage-1 FLARE v2 + ens4 Top-4/6 on !promoted queries)","verdict":"DROP","evidence":"Stage-1 added +55 disjoint Cond B Top-6 hits on np_0_4 (+7 Enveda, +2 TIMS, +46 Public NP; 15,691 pairs, 1.04 CU), but Phase 2 5-fold nested OOF vs Reach v3 read np_annotated -0.0013 [-0.0021,-0.0006] (K=4) and -0.0042 [-0.0053,-0.0031] (K=6, dirs DROP); live-OOF fixed-policy ablation also negative (-0.0003 to -0.0005)","why_failed":"Without spectral parent grounding (modcos to a measured reference spectrum), ungrounded enzymatic candidates have a 15:1-24:1 Stage-2 decoy-to-hit ratio above max_known_sp (102 decoys vs 7 hits at >max_known_sp+1.0; only 1/9 Enveda+TIMS hits beats max_known_sp), diluting specialist AP (0.7253->0.6980) and pool-relative features","rule":"Do not add ungrounded formula-level virtual candidate pools on top of Reach v3 regardless of Stage-1 Hit@25 gain unless candidates carry independent spectral grounding or achieve >=1:3 Stage-2 precision above max_known_sp","ref":"pipeline/results/track2_pickaxe_enzymatic/README.md"}
```

## 5. Files

- Production-clean module (archived on `origin/exp-w7a-pickaxe @ b1d4d521`, not merged): `pipeline/formula_to_isomer/pickaxe_virtual_index.py` + `pipeline/tests/test_pickaxe_virtual_index.py`
- Read-only reusable cache in `main/build/track2_pickaxe_enzymatic/` (`22` files, `20,427,718` B; manifest [`installed_on_main.json`](installed_on_main.json)): `colab_shards/shard_{0,1}_scores.parquet` (`15,691` Stage-2 pairs), `dev04_pool/*.json`, and `mine_upstream/*`
- Kill-test & Stage-1 records: [`stage1_prefilter_top20.json`](stage1_prefilter_top20.json), [`stage1_prefilter_top50.json`](stage1_prefilter_top50.json), [`stage1_prefilter_killtest.json`](stage1_prefilter_killtest.json), [`dev04_stage1_summary.json`](dev04_stage1_summary.json), [`dev04_stage1_folds04.json`](dev04_stage1_folds04.json), [`colab_plan_summary.json`](colab_plan_summary.json)
- Phase 2 records: [`run_pickaxe_phase2_eval.py`](run_pickaxe_phase2_eval.py), [`score_cache_manifest.json`](score_cache_manifest.json), [`phase2_report.json`](phase2_report.json), `judge_lao_*_dev04.json`, `judge_dirs_*_condA_dev04.json`, [`summary.json`](summary.json)
