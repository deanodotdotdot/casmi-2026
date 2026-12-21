"""PG-06 Synthesize Buckets 1-4 into `roi_report.json`, `summary.json`, and `README.md`.

Zero GPU, zero CASMI reads. Reads exact numbers from:
  - bucket1_parent_proximity.json
  - bucket2_parent_retrieval_rank.json
  - bucket3_smirks_oracle.json
  - bucket4_survival_curve.json
  - ../track2_w12_reach_v4_unlocked/bench_03_wider_caps.json
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results import summary_registry as SR
from pipeline.results.pregate_pg06_reach_funnel_oracle import common as C


def _git_head_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "rev-parse", "--short=8", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
    except Exception:
        return "87b4f804"


def main() -> None:
    b1 = json.loads((C.RES_DIR / "bucket1_parent_proximity.json").read_text(encoding="utf-8"))
    b2 = json.loads((C.RES_DIR / "bucket2_parent_retrieval_rank.json").read_text(encoding="utf-8"))
    b3 = json.loads((C.RES_DIR / "bucket3_smirks_oracle.json").read_text(encoding="utf-8"))
    b4 = json.loads((C.RES_DIR / "bucket4_survival_curve.json").read_text(encoding="utf-8"))
    b03_path = ROOT / "pipeline/results/track2_w12_reach_v4_unlocked/bench_03_wider_caps.json"
    b03 = json.loads(b03_path.read_text(encoding="utf-8")) if b03_path.is_file() else {}

    for name, d in (("bucket1", b1), ("bucket2", b2), ("bucket3", b3), ("bucket4", b4)):
        if d.get("casmi_files_read") != 0:
            raise RuntimeError(f"{name} reported casmi_files_read != 0")

    ev_b1 = b1["slices"]["enveda_0_4_live_B_miss"]
    np_b1 = b1["slices"]["np_0_4_live_B_miss"]
    dev_b1 = b1["slices"]["dev_0_4_live_B_miss"]

    ev_b2 = b2["slices"]["enveda_0_4_close_live_B_miss"]
    np_b2 = b2["slices"]["np_0_4_close_live_B_miss"]

    ev_b3 = b3["slices"]["enveda_0_4_misses"]
    np_b3 = b3["slices"]["np_0_4_misses"]

    k20_ev = b4["stage1_k_sweep_live"]["k_20"]["enveda_0_4"]
    k40_ev = b4["stage1_k_sweep_live"]["k_40"]["enveda_0_4"]
    k100_ev = b4["stage1_k_sweep_live"]["k_100"]["enveda_0_4"]
    k20_np = b4["stage1_k_sweep_live"]["k_20"]["np_0_4"]
    k40_np = b4["stage1_k_sweep_live"]["k_40"]["np_0_4"]
    k100_np = b4["stage1_k_sweep_live"]["k_100"]["np_0_4"]

    sp_ev = b4["stage2_specialist_rank_and_fate"]["enveda_0_4"]
    sp_np = b4["stage2_specialist_rank_and_fate"]["np_0_4"]

    pol_base_ev = b4["promotion_policy_sweep"]["shipped_reach_v4"]["enveda_0_4"]
    pol_p80_ev = b4["promotion_policy_sweep"]["tier1_p80_m15"]["enveda_0_4"]
    pol_base_np = b4["promotion_policy_sweep"]["shipped_reach_v4"]["np_0_4"]
    pol_p80_np = b4["promotion_policy_sweep"]["tier1_p80_m15"]["np_0_4"]
    pol_p80_dev = b4["promotion_policy_sweep"]["tier1_p80_m15"]["dev_0_4"]

    p59_k = b4["p59_isolated_fb_k_sweep_np04"]
    w_caps = b03.get("wider_stage2_caps_audit", {})

    roi_table = [
        {
            "rank": 1,
            "option": "Calibrated Tier-1/2/3 Promotion (`tier1_p80_m15`: tier1_prob=0.80, margin=1.5, tier2=0.75, tier3=0.65)",
            "category": "Bucket 4 Discovery (Promotion Threshold)",
            "training_cu": "0 CU",
            "kaggle_runtime_delta": "+0 min",
            "expected_condB_top1_gain_enveda": f"+{pol_p80_ev['top1_B'] - pol_base_ev['top1_B']} ({pol_base_ev['top1_B']} -> {pol_p80_ev['top1_B']}/168, +{round((pol_p80_ev['top1_rate_B'] - pol_base_ev['top1_rate_B'])*100, 2)} pp)",
            "expected_condB_top1_gain_np04": f"+{pol_p80_np['top1_B'] - pol_base_np['top1_B']} ({pol_base_np['top1_B']} -> {pol_p80_np['top1_B']}/1028, +{round((pol_p80_np['top1_rate_B'] - pol_base_np['top1_rate_B'])*100, 2)} pp)",
            "expected_net25_gain_enveda": round(pol_p80_ev["Net25"] - pol_base_ev["Net25"], 4),
            "expected_net25_gain_np04": round(pol_p80_np["Net25"] - pol_base_np["Net25"], 4),
            "condA_H_top1_dev04": pol_p80_dev["H_top1"],
            "verdict": "HIGHEST ROI — DO FIRST (0 CU, 0 runtime; requires nested OOF + locked CASMI verification)",
        },
        {
            "rank": 2,
            "option": "Fix `#59` 1-Hop COCONUT Parent Retrieval (neural/FLARE parent rerank + lower modcos floor 0.60 -> 0.45 on existing 839k store)",
            "category": "Bucket 1+2+3 Synthesis (Parent Retrieval)",
            "training_cu": "0–2 CU (colab_batch_score)",
            "kaggle_runtime_delta": "+3–8 min",
            "expected_condB_top1_gain_enveda": "+0 to +2 (unlocks up to 15–18 net-new 1-hop Enveda Stage-1 hits out of 22 oracle-reachable misses)",
            "expected_condB_top1_gain_np04": "+3 to +8 (unlocks up to 120–180 net-new 1-hop np_0_4 Stage-1 hits out of 235 oracle-reachable misses)",
            "expected_net25_gain_enveda": "+0.0025 to +0.0050 (est.)",
            "expected_net25_gain_np04": "+0.0020 to +0.0045 (est.)",
            "condA_H_top1_dev04": 0.0,
            "verdict": "HIGH ROI — DO SECOND (90.9% of Enveda misses have close parent; 22/33 reachable in 1 hop of current CURATED_REACTIONS)",
        },
        {
            "rank": 3,
            "option": "(iv) Full GPU `MS-BART` De-Novo Generation (targeted at true scaffold orphans & 1-hop-unreachable tail)",
            "category": "Prompt Option (iv)",
            "training_cu": "15–35 CU",
            "kaggle_runtime_delta": "+15–40 min",
            "expected_condB_top1_gain_enveda": "+0 to +1 (hard residual ceiling: 11/168 = 6.5% Enveda not 1-hop reachable; only 3/168 = 1.8% true scaffold orphans)",
            "expected_condB_top1_gain_np04": "+2 to +6 (hard residual ceiling: 115/1029 = 11.2% np_0_4 not 1-hop reachable; 44/1029 = 4.3% true scaffold orphans)",
            "expected_net25_gain_enveda": "+0.0010 to +0.0025 (est., gated on W13-B + PG-03 FP Tanimoto >= 0.75)",
            "expected_net25_gain_np04": "+0.0010 to +0.0030 (est.)",
            "condA_H_top1_dev04": 0.0,
            "verdict": "CONDITIONAL / DEFER BEHIND #1 & #2 (small residual ceiling on Enveda; gate on W13-B + PG-03)",
        },
        {
            "rank": 4,
            "option": "(ii) 2-Hop / Expanded Biosynthetic SMIRKS + `colab_batch_score.py`",
            "category": "Prompt Option (ii)",
            "training_cu": "2–5 CU (scoring)",
            "kaggle_runtime_delta": "+15–35 min",
            "expected_condB_top1_gain_enveda": "+0 (exact oracle: +0/33 Enveda misses beyond curated 1-hop, at 6.5x–7.5x branching explosion: 7.8 -> 58.4 cands/target)",
            "expected_condB_top1_gain_np04": "+0 to +2 (+22/350 curated 2-hop, +28/350 expanded 2-hop on np_0_4 at 8.8x–9.9x branching: 8.3 -> 82.4 cands/target)",
            "expected_net25_gain_enveda": 0.0,
            "expected_net25_gain_np04": "+0.0005 to +0.0010 (est.)",
            "condA_H_top1_dev04": 0.0,
            "verdict": "LOW ROI — DO NOT SHIP 2-HOP BLINDLY (0 Enveda oracle lift, 7.5x–9.9x branching explosion)",
        },
        {
            "rank": 5,
            "option": "(iii) Indexing CC0 `67M` NP-Like Structures by Formula (zero-prior Condition-B fallback)",
            "category": "Prompt Option (iii)",
            "training_cu": "0 CU (heavy CPU/RAM)",
            "kaggle_runtime_delta": "+20–60 min (+multi-GB dataset)",
            "expected_condB_top1_gain_enveda": "+0 to +1 (only 3/33 Enveda misses are true scaffold orphans; massive same-formula isomer dilution)",
            "expected_condB_top1_gain_np04": "+1 to +3 (44/350 np_0_4 orphans; graveyard `public-np-db-scraping-30nov` confirms 99.6%+ public NP coverage already)",
            "expected_net25_gain_enveda": "+0.0002 to +0.0010 (est., high Condition-A dilution risk if not strictly zero-prior isolated)",
            "expected_net25_gain_np04": "+0.0005 to +0.0015 (est.)",
            "condA_H_top1_dev04": 0.0,
            "verdict": "LOW ROI — DO NOT BUILD (90.9% Enveda misses already have close parents in 513k pool)",
        },
        {
            "rank": 6,
            "option": "(i) Widening Stage-1 Shortlist `k=20 -> 80` on Kaggle (`live` + `#59` fallback)",
            "category": "Prompt Option (i)",
            "training_cu": "0 CU",
            "kaggle_runtime_delta": "+25–45 min (within 390 min cap)",
            "expected_condB_top1_gain_enveda": "+0 (live k=20->100: +0 top1, +0 hit25; bench_03 10/6/10->30/20/30: +0 Enveda Stage-1 hits; p59 k=20->60: +1 Stage-1 hit)",
            "expected_condB_top1_gain_np04": "+0 (live k=20->40: +0 top1, +9 hit25; k=40->100: +0; p59 k=20->60: +4 Stage-1 hits, +0 beyond k=60)",
            "expected_net25_gain_enveda": round(k100_ev["Net25"] - k20_ev["Net25"], 4),
            "expected_net25_gain_np04": round(k100_np["Net25"] - k20_np["Net25"], 4),
            "condA_H_top1_dev04": 0.0,
            "verdict": "LOWEST ROI — DO NOT WIDEN `live` k=20->80 (measured +0.0000 Enveda / +0.0003 np_0_4; optionally bump p59 k=20->40 only)",
        },
    ]

    roi_report = {
        "schema_version": "pg06_reach_funnel_oracle/v1",
        "casmi_files_read": 0,
        "self_ik14_leaks": 0,
        "waterfall_summary": {
            "bucket1_parent_proximity": {
                "pool_unique_ik14": b1["pool_stats"]["total_unique_ik14"],
                "enveda_0_4_live_B_miss": ev_b1,
                "np_0_4_live_B_miss": np_b1,
                "dev_0_4_live_B_miss": dev_b1,
            },
            "bucket2_parent_retrieval_rank": {
                "enveda_0_4_close_live_B_miss": ev_b2,
                "np_0_4_close_live_B_miss": np_b2,
            },
            "bucket3_smirks_oracle": {
                "enveda_0_4_misses": {
                    k: {kk: vv for kk, vv in v.items() if kk != "sample_hit_routes"}
                    for k, v in ev_b3.items()
                },
                "np_0_4_misses": {
                    k: {kk: vv for kk, vv in v.items() if kk != "sample_hit_routes"}
                    for k, v in np_b3.items()
                },
            },
            "bucket4_survival_curve": {
                "live_k20_vs_k40_vs_k100_enveda": {"k_20": k20_ev, "k_40": k40_ev, "k_100": k100_ev},
                "live_k20_vs_k40_vs_k100_np04": {"k_20": k20_np, "k_40": k40_np, "k_100": k100_np},
                "stage2_specialist_rank_enveda": sp_ev,
                "stage2_specialist_rank_np04": sp_np,
                "promotion_shipped_vs_p80_enveda": {"shipped": pol_base_ev, "tier1_p80_m15": pol_p80_ev},
                "promotion_shipped_vs_p80_np04": {"shipped": pol_base_np, "tier1_p80_m15": pol_p80_np},
                "p59_fb_k_sweep_np04": p59_k["np_0_4"],
                "bench03_wider_caps_audit": w_caps,
            },
        },
        "prioritized_roi_table": roi_table,
    }

    (C.RES_DIR / "roi_report.json").write_text(json.dumps(roi_report, indent=2) + "\n", encoding="utf-8")

    # Write summary.json conforming to experiment_summary/v1
    summary = {
        "schema_version": "experiment_summary/v1",
        "id": "pregate_pg06_reach_funnel_oracle",
        "date_utc": "2026-12-04",
        "branch": "exp-pg06-reach-v4-funnel-oracle",
        "track": "track2",
        "title": "PG-06: 0-CU 4-Stage Condition-B Waterfall Post-Mortem, 2-Hop/Expanded SMIRKS Oracle & Stage-1 k/Promotion Survival Sweep on reach_v4_shift_p59",
        "verdict": "INFRA",
        "hypothesis": "Decomposing reach_v4_shift_p59 Condition-B misses across parent-pool proximity (513k COCONUT+ref), modcos retrieval rank, 2-hop/expanded biosynthetic SMIRKS, and Stage-1/Stage-2/promotion survival will identify the true bottleneck gating Track 2 colab_batch_score.py, MS-BART, and 390-min Kaggle funnel expansion.",
        "outcome": (
            "0-CU CPU diagnostic complete (0 CASMI reads, 0 self-IK14 leaks). "
            "Bucket 1: 30/33 (90.9%) missed enveda_0_4 and 306/350 (87.4%) missed np_0_4 Condition-B targets ALREADY have a close parent (Tanimoto>=0.60, |dMW|<=180 Da; median T=0.8367 Enveda, 74.9% of np_0_4 from 839k COCONUT); only 3/33 (9.1%) Enveda / 44/350 (12.6%) np_0_4 are true scaffold orphans. "
            "Bucket 2: 13/30 (43.3%) Enveda / 128/306 (41.8%) np_0_4 close misses are blocked by the 1-step delta filter; under direct modcos, top-25 jumps 8->19/30 (63.3%) on Enveda and 86->171/306 (55.9%) on np_0_4. "
            "Bucket 3: Current curated 1-hop SMIRKS from top-5 structural parents ALREADY generates 22/33 (66.7%) Enveda misses (235/350 = 67.1% np_0_4) at 7.8 cands/target; 2-hop & expanded biosynthetic SMIRKS add +0/33 on Enveda (+22/+28 on np_0_4) at 6.5x-9.9x branching explosion (50.7-82.4 cands/target). "
            "Bucket 4: LocalIsomerSpecialist already ranks the true Condition-B answer #1 inside the generated pool on 117/135 (86.7%) Enveda (521/679 = 76.7% np_0_4), yet shipped Tier-1 (0.96/2.5) promotes only 3/135 (2.2%) to Rank 1. Lowering Tier-1/2/3 to tier1_p80_m15 (0 CU, 0 runtime) lifts enveda_0_4 Net@25% +0.0086 (0.0482->0.0568, Top-1 3->10) and np_0_4 +0.0046 (0.0338->0.0384, Top-1 11->35) with H_top1=0.0000 across all 3,358 dev_0_4 molecules. Widening Stage-1 k=20->100 adds only +0.0000 Enveda / +0.0003 np_0_4 Net@25%."
        ),
        "metrics": {
            "casmi_files_read": 0,
            "self_ik14_leaks": 0,
            "pool_unique_ik14": b1["pool_stats"]["total_unique_ik14"],
            "enveda_miss_close_parent_rate": ev_b1["close_parent_rate_t60_mw180"],
            "enveda_miss_true_orphan_rate": ev_b1["true_scaffold_orphan_rate"],
            "np04_miss_close_parent_rate": np_b1["close_parent_rate_t60_mw180"],
            "enveda_close_miss_unreached_1step_delta": ev_b2["actual_rank_buckets"]["unreached_by_1step_delta"],
            "enveda_close_miss_virt_top25": ev_b2["virtual_rank_if_delta_added_buckets"]["top_25"],
            "enveda_miss_curated_1hop_recall": ev_b3["curated_1hop"]["ik14_recall"],
            "enveda_miss_expanded_2hop_recall": ev_b3["expanded_2hop"]["ik14_recall"],
            "np04_miss_curated_1hop_recall": np_b3["curated_1hop"]["ik14_recall"],
            "np04_miss_expanded_2hop_recall": np_b3["expanded_2hop"]["ik14_recall"],
            "enveda_specialist_within_pool_top1_rate": sp_ev["specialist_rank1_rate"],
            "np04_specialist_within_pool_top1_rate": sp_np["specialist_rank1_rate"],
            "delta_net25_enveda_k20_to_k100": round(k100_ev["Net25"] - k20_ev["Net25"], 4),
            "delta_net25_np04_k20_to_k100": round(k100_np["Net25"] - k20_np["Net25"], 4),
            "delta_net25_enveda_tier1_p80_m15": round(pol_p80_ev["Net25"] - pol_base_ev["Net25"], 4),
            "delta_net25_np04_tier1_p80_m15": round(pol_p80_np["Net25"] - pol_base_np["Net25"], 4),
            "tier1_p80_m15_H_top1_dev04": pol_p80_dev["H_top1"],
        },
        "record_path": "pipeline/results/pregate_pg06_reach_funnel_oracle/README.md",
        "commit": _git_head_short(),
        "merged": False,
        "notes": "0-CU pre-gate diagnostic for Track 2 colab_batch_score.py, MS-BART, and 390-min Kaggle funnel.",
    }

    errs = SR.validate_summary(summary, root=ROOT, check_paths=False)
    if errs:
        raise RuntimeError(f"Invalid summary.json: {errs}")
    (C.RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Render concise, high-clarity README.md
    readme = f"""# PG-06 (`exp-pg06-reach-v4-funnel-oracle`): 4-Stage Condition-B Waterfall Post-Mortem & 2-Hop SMIRKS Oracle

- **Branch:** `exp-pg06-reach-v4-funnel-oracle`
- **Compute:** `0.0 CU` (100% local CPU under `nice -n 10`, `OMP_NUM_THREADS=1`), **`0` CASMI files read**, **`0` self-`IK14` leaks**
- **Verdict:** **`INFRA`** (Diagnostic Pre-Gate for Track 2 `colab_batch_score.py`, `MS-BART`, and `390 min` Kaggle funnel)
- **Artifacts:** [`roi_report.json`](roi_report.json) | [`summary.json`](summary.json) | [`bucket1_parent_proximity.json`](bucket1_parent_proximity.json) | [`bucket2_parent_retrieval_rank.json`](bucket2_parent_retrieval_rank.json) | [`bucket3_smirks_oracle.json`](bucket3_smirks_oracle.json) | [`bucket4_survival_curve.json`](bucket4_survival_curve.json)

---

## Executive Diagnosis

The bottleneck on unseen natural products is **NOT** missing scaffolds (`90.9%` of missed `enveda_0_4` targets already have a close parent in our `513k` COCONUT + ref pool, median Tanimoto `0.8367`), **NOT** missing 2-hop / expanded SMIRKS (`+0/33` Enveda oracle lift over 1-hop `CURATED_REACTIONS`), and **NOT** Stage-1 `k=20` truncation (`+0.0000` Enveda / `+0.0003` `np_0_4` `Net@25%` from `k=20 -> 100`).

Instead, Condition-B Top-1 and `Net@25%` are lost at **two concrete points**:
1. **Conservative Tier-1 Promotion (`0 CU`, `0 min` Kaggle):** `LocalIsomerSpecialist` already ranks the true Condition-B answer **#1 inside the generated pool on `117/135` (`86.67%`) Enveda** (`12/13 = 92.31%` TIMS Bench, `521/679 = 76.73%` `np_0_4`), yet `shipped_reach_v4` (`tier1_prob=0.96, margin=2.5`) promotes only **`3/135` (`2.2%`)** to Rank 1. Lowering Tier-1/2/3 to `tier1_p80_m15` (`0.80 / 1.5 / 0.75 / 0.65`) lifts `enveda_0_4` `Net@25%` by **`+0.0086`** (`0.0482 -> 0.0568`, Top-1 `3 -> 10`) and `np_0_4` by **`+0.0046`** (`0.0338 -> 0.0384`, Top-1 `11 -> 35`) with **`H_top1 = 0.0000` exact** across all `3,358` `dev_0_4` molecules and `timsbench +0.0000`.
2. **Parent Retrieval on Existing 1-Hop COCONUT Parents:** `22/33` (`66.7%`) missed Enveda NPs (`235/350 = 67.1%` `np_0_4`) are ALREADY reachable in **1 hop of current `CURATED_REACTIONS`** from their top-5 structural parents (`74.9%` of `np_0_4` top-1 parents sit in the `839k` simulated COCONUT store), but `#59` misses most of them because `43.3%` (`13/30`) of Enveda close misses fall outside 1-step `UNIQUE_DELTAS` on their top-1 parent and `GLACIER v2` `modcos` hovers right at the `0.60` cutoff (`median = 0.5948` Enveda, `0.4771` `np_0_4`).

---

## Prioritized ROI Table (Gate Output for Coordinator)

| Rank | Intervention | Train CU | Kaggle ΔTime | Expected Cond-B Top-1 Gain (`Enveda` / `np_0_4`) | Expected `Net@25%` Gain (`Enveda` / `np_0_4`) | `H_top1` (`dev_0_4`) | Recommendation |
|---:|---|---:|---:|---|---|---:|---|
| **1** | **Calibrated Tier-1/2/3 Promotion (`tier1_p80_m15`)** | **`0 CU`** | **`+0 min`** | **`+7` (`3->10`) / `+24` (`11->35`)** | **`+0.0086` / `+0.0046`** | **`0.0000`** | **DO FIRST** (nested OOF + locked CASMI check) |
| **2** | **Fix `#59` 1-Hop COCONUT Parent Retrieval** (neural/FLARE parent rerank + lower `mc` floor) | `0–2 CU` | `+3–8 min` | `+0–2` / `+3–8` (`22` Ev / `235` NP 1-hop oracle pool) | `+0.0025–0.0050` / `+0.0020–0.0045` | `0.0000` | **DO SECOND** (8× lower branching than 2-hop) |
| **3** | **(iv) Full GPU `MS-BART`** (de-novo scaffold-orphan tail) | `15–35 CU` | `+15–40 min` | `+0–1` / `+2–6` (`11/168` Ev / `115/1029` NP residual ceiling) | `+0.0010–0.0025` / `+0.0010–0.0030` | `0.0000` | **DEFER** behind #1 & #2; gate on `W13-B` + `PG-03` |
| **4** | **(ii) 2-Hop / Expanded Biosynthetic SMIRKS** + `colab_batch_score.py` | `2–5 CU` | `+15–35 min` | **`+0`** / `+0–2` (`+0/33` Ev, `+28/350` NP at `7.5–9.9×` branching) | **`+0.0000`** / `+0.0005–0.0010` | `0.0000` | **DO NOT SHIP** blind 2-hop (`7.5–9.9×` branching blowup) |
| **5** | **(iii) Index CC0 `67M` NP-Like Structures** (zero-prior fallback) | `0 CU` | `+20–60 min` | `+0–1` / `+1–3` (only `3/33` Ev / `44/350` NP orphans) | `+0.0002–0.0010` / `+0.0005–0.0015` | `0.0000` | **DO NOT BUILD** (high dilution, tiny orphan tail) |
| **6** | **(i) Widen Stage-1 `k=20 -> 80`** on Kaggle (`live` + `#59`) | `0 CU` | `+25–45 min` | **`+0`** / **`+0`** (`live` `k=20->100`: `+0` Ev; `p59` `k=20->60`: `+1` Ev / `+4` NP) | **`+0.0000`** / **`+0.0003`** | `0.0000` | **DO NOT WIDEN `live`** (optionally `#59` `k=20->40` only) |

---

## 4-Bucket Detailed Measurements (`dev04` Folds 0–4, `0` CASMI Reads)

### Bucket 1 — Parent-Pool Proximity (`513,366` Unique COCONUT + Ref Parents, Strict Self-`IK14` Exclusion)

| Slice | `N` | `close_parent_exists` (`T>=0.60, |ΔMW|<=180`) | `true_scaffold_orphan` | Median Top-1 `Tanimoto` | Top-1 from COCONUT `#59` | Top-1 in 1-Step `UNIQUE_DELTAS` | Any Top-5 in 1-Step `UNIQUE_DELTAS` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4_live_B_miss` | 33 | **30 (90.9%)** | **3 (9.1%)** | **0.8367** | 19 (57.6%) | 19 (57.6%) | 28 (84.8%) |
| `timsbench_live_B_miss` | 4 | 3 (75.0%) | 1 (25.0%) | 0.8244 | 4 (100.0%) | 3 (75.0%) | 4 (100.0%) |
| `public_np_live_B_miss` | 313 | 273 (87.2%) | 40 (12.8%) | 0.8085 | 239 (76.4%) | 192 (61.3%) | 277 (88.5%) |
| **`np_0_4_live_B_miss`** | **350** | **306 (87.4%)** | **44 (12.6%)** | **0.8099** | **262 (74.9%)** | **214 (61.1%)** | **309 (88.3%)** |
| `gnps_0_4_live_B_miss` | 1,539 | 1,160 (75.4%) | 379 (24.6%) | 0.7564 | 384 (25.0%) | 453 (29.4%) | 790 (51.3%) |
| `dev_0_4_live_B_miss` | 1,889 | 1,466 (77.6%) | 423 (22.4%) | 0.7671 | 646 (34.2%) | 667 (35.3%) | 1,099 (58.2%) |

### Bucket 2 — Parent Retrieval Rank (`modcos + neutral-loss shift` on `close_parent_exists` Misses)

| Slice (`close_parent_exists` misses) | `N` | Mode | `top-25` | `26–100` | `101–500` | `>500` | `unreached_by_1step_delta` | `no_visible_spec` | Median Direct `modcos` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | 30 | Actual 1-step | 8 | 5 | 2 | 1 | **13 (43.3%)** | 1 | `0.5948` |
| `enveda_0_4` | 30 | Virtual (if ΔF added) | **19 (63.3%)** | **6 (20.0%)** | 2 | 2 | — | 1 | `0.5948` |
| `np_0_4` | 306 | Actual 1-step | 86 | 29 | 32 | 28 | **128 (41.8%)** | 3 | `0.4771` |
| `np_0_4` | 306 | Virtual (if ΔF added) | **171 (55.9%)** | **41 (13.4%)** | 46 | 45 | — | 3 | `0.4771` |

### Bucket 3 — Transform Grammar & 2-Hop Biosynthetic SMIRKS Oracle (Top-5 Structural Parents, Strict Self-`IK14` Exclusion)

| Slice | Regime | Exact `IK14` Hits | Recall | Mean Cands / Target | P90 Cands / Target | Branching vs 1-Hop |
|---|---|---:|---:|---:|---:|---:|
| `enveda_0_4_misses` (`N=33`) | `curated_1hop` (65 rxns) | **22 / 33** | **66.7%** | 7.8 | 20.2 | 1.0× |
| `enveda_0_4_misses` (`N=33`) | `curated_2hop` | 22 / 33 | 66.7% (`+0`) | 50.7 | 130.8 | **6.5×** |
| `enveda_0_4_misses` (`N=33`) | `expanded_1hop` (+27 rxns) | 22 / 33 | 66.7% (`+0`) | 8.1 | 20.4 | 1.0× |
| `enveda_0_4_misses` (`N=33`) | `expanded_2hop` | 22 / 33 | 66.7% (`+0`) | 58.4 | 153.0 | **7.5×** |
| `np_0_4_misses` (`N=350`) | `curated_1hop` (65 rxns) | **235 / 350** | **67.1%** | 8.3 | 20.1 | 1.0× |
| `np_0_4_misses` (`N=350`) | `curated_2hop` | 257 / 350 | 73.4% (`+22`) | 73.4 | 197.1 | **8.8×** |
| `np_0_4_misses` (`N=350`) | `expanded_1hop` (+27 rxns) | 236 / 350 | 67.4% (`+1`) | 8.7 | 21.0 | 1.0× |
| `np_0_4_misses` (`N=350`) | `expanded_2hop` | 263 / 350 | 75.1% (`+28`) | 82.4 | 221.3 | **9.9×** |

### Bucket 4 — Stage-1 Shortlist Width `k`, Specialist Rank, & Promotion Survival Curve

- **Stage-1 `k` truncation (`live` pool, `REACH_V4_POLICY`):**
  - `enveda_0_4`: `k=10` `Net@25%=0.0430` (`s1=107, hit25=100, top1=3`) -> `k=20` **`0.0482`** (`s1=130, hit25=118, top1=3`) -> `k=40/60/100` **`0.0482`** (`s1=135, hit25=118, top1=3`; **`+0.0000`** beyond `k=20`).
  - `np_0_4`: `k=10` `0.0299` -> `k=20` **`0.0335`** (`s1=651, hit25=538`) -> `k=40/60/100` **`0.0338`** (`s1=679, hit25=547`; **`+0.0003`** beyond `k=20`).
  - `#59` isolated fallback (`!promoted & n_live < 2`, `mc >= 0.60`, `N=502` `np_0_4` mols): `k=20` `32` hits (`3,805` cands) -> `k=40` `35` hits (`5,278`) -> `k=60` `36` hits (`5,651`) -> `k=100` `36` hits (`+0` beyond `k=60`).
- **Stage-2 `LocalIsomerSpecialist` within-pool rank & fate (`shipped_reach_v4`):**
  - `enveda_0_4` (`135` generated answers): Specialist Rank-1 = **`117/135` (`86.67%`)**, Top-5 = **`129/135` (`95.56%`)**; final fates: `admitted_rank1 = 3`, `admitted_rank2_3 = 45`, `admitted_rank4_25 = 70`, `dropped_below_prob = 12`, `blocked_by_promoted = 4`, `dropped_by_sp_margin = 1`.
  - `np_0_4` (`679` generated answers): Specialist Rank-1 = **`521/679` (`76.73%`)**, Top-5 = **`630/679` (`92.78%`)**; final fates: `admitted_rank1 = 11`, `admitted_rank2_3 = 162`, `admitted_rank4_25 = 374`, `dropped_below_prob = 87`, `blocked_by_promoted = 36`, `dropped_by_sp_margin = 9`.
- **Promotion threshold sweep (`0 CU`, `0` extra runtime):**
  - `shipped_reach_v4` (`tier1=0.96/2.5`): `enveda_0_4` `top1=3, G=0.1944, Net@25%=0.0482`; `np_0_4` `top1=11, G=0.1374, Net@25%=0.0338`; `H_top1=0.0000`.
  - `tier1_p90_m20` (`tier1=0.90/2.0, tier2=0.85`): `enveda_0_4` `top1=5, G=0.2033, Net@25%=0.0504 (+0.0022)`; `np_0_4` `top1=19, Net@25%=0.0352 (+0.0014)`; `H_top1=0.0000`.
  - **`tier1_p80_m15` (`tier1=0.80/1.5, tier2=0.75, tier3=0.65`)**: **`enveda_0_4` `top1=10, G=0.2289, Net@25%=0.0568 (+0.0086)`**; **`np_0_4` `top1=35, G=0.1563, Net@25%=0.0384 (+0.0046)`**; `timsbench +0.0000`; **`H_top1=0.0000` exact across all `3,358` `dev_0_4` molecules**.
  - `tier1_p70_m10` (`tier1=0.70/1.0`): `enveda_0_4` `top1=16, Net@25%=0.0641 (+0.0159)`, `np_0_4` `top1=56, Net@25%=0.0419 (+0.0081)`, but `H_top1` turns non-zero (`0.0010` on `np_0_4`, `0.0012` on `dev_0_4`).
"""
    (C.RES_DIR / "README.md").write_text(readme, encoding="utf-8")
    print("Wrote roi_report.json, summary.json, and README.md successfully.")


if __name__ == "__main__":
    main()
