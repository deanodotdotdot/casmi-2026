# 0-CU Combined Evaluation of Reach Sources `#19` + `#22` + `#29` through Reach v3 (`#15`) Tiered Placement

**Branch:** `exp-w5-reach-combined-eval`. **Compute:** `0 CU` (reused cached Stage-2 scores verified `9/9` identical checkpoint SHA-256 and `0.00e+00` overlap diff across all four caches). **CASMI files read:** `0`. **Verdict:** **`INCONCLUSIVE` / Not kept over Reach v3 (`#15`)**.

## Key Findings

1. **Combining `#19` (MMP v2) + `#22` (Formula rescue) + `#29` (Dual-parent recomb) and refitting OOF through `#15` tiered placement (`refit_all_v3`) does not clear statistical significance over `#15` alone (`live_v3`):**
   - `np_annotated` Net@25%: **`+0.00063 [-0.00039, +0.00166]`** (`noref`, `+35/-40` Condition B answers) and **`+0.00074 [-0.00028, +0.00177]`** (`twins`).
   - `enveda_0_4`: **`+0.00155 [-0.00115, +0.00438]`** (`noref` and `twins`).
   - `dev_pubchem_only`: **`+0.00179 [+0.00040, +0.00326]`** (`noref`).
   - Official `judge.py lao` reads `KEEP` (`np_annotated +0.0314`, `H_top1 = 0.0000`) and `judge.py dirs` reads `INCONCLUSIVE` (`NP04 noref -0.0005`, no `DROP`), confirming safety, but the marginal gain over `#15` is indistinguishable from zero due to refit churn (`+35/-40`) across the expanded pool (`74,485 -> 110,128` Condition B rows).
2. **Eliminating refit churn and slot displacement via strict fallback-only admission (`fallback_19_22_v3`: admit `#19` + `#22` ONLY when `live` fills `< 2` slots) recovers a clean, strictly positive, zero-harm gain — but still under `+0.001`:**
   - `np_annotated` Net@25%: **`+0.00081 [+0.00040, +0.00129]`** in both `noref` and `twins` (**`+14/-0`** Condition B answers, **zero lost**, **`dH = 0.00000`**).
   - `enveda_0_4`: **`+0.00134 [-0.00003, +0.00309]`**; `timsbench`: **`+0.0029 [0.0000, +0.0088]`**; `dev_pubchem_only`: **`+0.00232 [+0.00132, +0.00341]`**; `dev_0_4`: **`+0.00117 [+0.00087, +0.00148]`**.
   - Official `judge.py lao` reads `KEEP` (`np_annotated +0.0316`, `H_top1 = 0.0000`) and `judge.py dirs` reads `INCONCLUSIVE` (`NP04 noref -0.0004`, `Enveda -0.0003`, identical to `live_v3`, zero `DROP`).
   - Every single individual source improved when switched from refit OOF to fallback-only admission (`#19`: `-0.00001 -> +0.00051 [+0.00021, +0.00087]`, `+9/-0`; `#22`: `+0.00006 -> +0.00040 [+0.00008, +0.00079]`, `+6/-0`).
3. **Why naive frozen-`live` scoring on `#29` (`frozen_29_v3`, `frozen_all_v3`) appears large (`+0.0041`) yet FAILS `judge.py dirs` (`DROP`):**
   - `#29` (`glyco_dpr`) injects additional `sources` (`glyco_parent`/`has_vnp1`) and `n_routes` onto both existing `live` candidates and new `#29` candidates.
   - Scoring that shifted feature distribution with a frozen specialist trained only on `live` causes `4×` more Condition A Tier-2/3 insertions (`4/35 -> 22/144` place 2/3 in Condition A), driving Condition A harm from `-0.0004` to `-0.0011` (`NP04`) and `-0.0013` (`Enveda`) — an explicit **`DROP`** on `judge.py dirs`.
   - Adding `#29` even in fallback-only mode (`fallback_all_v3`) raised Condition A Tier-2/3 insertions from `4/35` to `9/85`, tripping `judge.py dirs` `DROP` (`NP04 -0.0006 [-0.0010, -0.0003]`, `Enveda -0.0008`).
   - Once properly recalibrated by refitting (`refit_29_v3`), Condition A Tier-2/3 insertions return to `5/34` and the true calibrated gain is `+0.00082 [-0.00008, +0.00173]`.
4. **Conclusion:** Even combined and routed through `#15`'s tiered placement without refit churn, `#19`, `#22`, and `#29` yield `< +0.001` on `np_annotated` Net@25% (`+0.0006` refit, `+0.0008` zero-harm fallback `#19+#22`) — too small to justify wiring three additional Stage-1 generators into Kaggle runtime. All three held ideas (`#19`, `#22`, `#29`) are cleanly closed.

## Paired Differences vs. `#15` Tiered Baseline (`live_v3`, `dev04`, `noref`)

All variants use `REACH_V3_POLICY` (`prob >= 0.16`, `tier3_prob = 0.70`, `tier2_prob = 0.90`, `tier2_margin = 1.5`, `kmax = 2`, `H_top1 = 0.0000`), except `live_v2` and `refit_all_v2` (`REACH_V2_POLICY`). 95% paired bootstrap intervals use 10,000 draws (`seed = 2026`).

| Variant | `np_annotated` Net@25% | Paired `dNet@25%` [95% CI] | Cond B `+`/`-` | `enveda_0_4` `dNet@25%` | `dev_pubchem_only` `dNet@25%` | Cond A `p2/p3` | `judge.py dirs` |
|---|---:|---|---:|---:|---:|---:|---|
| `live_v2` (Reach v2 parity) | +0.02443 | -0.00632 [-0.00742, -0.00527] | +10/-0 | -0.01057 | +0.00061 | 0/0 | — |
| **`live_v3` (`#15` baseline)** | **+0.03075** | **baseline** | — | **+0.0447 (abs)** | **+0.0077 (abs)** | **4/35** | **`INCONCLUSIVE` (-0.0004)** |
| `refit_19_v3` (`live + #19`) | +0.03074 | -0.00001 [-0.00063, +0.00063] | +16/-14 | +0.00161 | -0.00008 | 2/26 | — |
| `refit_22_v3` (`live + #22`) | +0.03081 | +0.00006 [-0.00043, +0.00056] | +7/-7 | +0.00145 | +0.00190 | 4/39 | — |
| `refit_29_v3` (`live + #29`) | +0.03157 | +0.00082 [-0.00008, +0.00173] | +26/-30 | +0.00018 | +0.00089 | 5/34 | — |
| `refit_19_22_v3` | +0.03065 | -0.00010 [-0.00082, +0.00063] | +19/-19 | +0.00097 | +0.00142 | 2/31 | — |
| **`refit_all_v3` (`+#19+#22+#29`)** | **+0.03138** | **+0.00063 [-0.00039, +0.00166]** | **+35/-40** | **+0.00155** | **+0.00179** | **5/32** | **`INCONCLUSIVE` (-0.0005)** |
| `refit_all_v2` (Reach v2 policy) | +0.02510 | -0.00565 [-0.00700, -0.00431] | +40/-26 | -0.00964 | +0.00112 | 0/0 | — |
| `fallback_19_v3` | +0.03126 | +0.00051 [+0.00021, +0.00087] | +9/-0 | +0.00064 | +0.00059 | 4/36 | — |
| `fallback_22_v3` | +0.03115 | +0.00040 [+0.00008, +0.00079] | +6/-0 | +0.00124 | +0.00195 | 4/37 | — |
| `fallback_29_v3` | +0.03107 | +0.00031 [-0.00010, +0.00078] | +10/-0 | +0.00037 | +0.00017 | 6/76 | — |
| **`fallback_19_22_v3` (zero-churn)** | **+0.03157** | **+0.00081 [+0.00040, +0.00129]** | **+14/-0** | **+0.00134** | **+0.00232** | **4/38** | **`INCONCLUSIVE` (-0.0004)** |
| `fallback_all_v3` | +0.03161 | +0.00086 [+0.00029, +0.00148] | +20/-0 | +0.00133 | +0.00242 | 9/85 | **`DROP` (-0.0006)** |
| `frozen_29_v3` (uncalibrated) | +0.03481 | +0.00406 [+0.00300, +0.00519] | +36/-8 | +0.00504 | +0.00157 | 22/144 | **`DROP` (-0.0011)** |
| `frozen_all_v3` (uncalibrated) | +0.03467 | +0.00392 [+0.00278, +0.00514] | +46/-21 | +0.00491 | +0.00291 | 20/138 | **`DROP` (-0.0009)** |

`twins` matches `noref` within `0.0001–0.0002` across all calibrated variants (`refit_all_v3`: `+0.00074 [-0.00028, +0.00177]`; `fallback_19_22_v3`: `+0.00081 [+0.00040, +0.00129]`).

## Files

- Script: [`eval_combined_reach.py`](eval_combined_reach.py)
- Full report JSON: [`combined_eval_report.json`](combined_eval_report.json)
- Structured summary: [`summary.json`](summary.json)
- Official apples-to-apples judge records (`--base-a-dir`, `--no-log`):
  - `judge_lao_{live_v3,refit_all_v3,fallback_19_22_v3,fallback_all_v3,frozen_all_v3,frozen_29_v3}_{noref,twins}_dev04.json`
  - `judge_dirs_{live_v3,refit_all_v3,fallback_19_22_v3,fallback_all_v3,frozen_all_v3,frozen_29_v3}_condA_dev04.json`
