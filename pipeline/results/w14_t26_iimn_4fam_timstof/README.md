# Wave 14-3 Task Card T26: 4-Family Unanimous Consensus + Co-Eluting IIMN Real Bruker `timsTOF` NP Pack (`E13`) — Phase 1 (`0-CU`) Kill-Test

**VERDICT: `DROP` (`0 CU`, `0` GPU allocated, `0` CASMI reads, `0` `sealed_1_3` reads).**

## 1. Executive Summary

We evaluated whether unanimous 4-family Rank-1 consensus (`ens4` + `GLACIER v2` + `FLARE v2` + `W13-C1`, with BOTH `ens4` and `W13-C1` z-scores strictly recomputed over each molecule's evaluated candidate subset) combined with co-eluting IIMN multi-adduct neutral-mass locking (`|ΔRT| <= 2.5 s`, `<= 10 ppm`) can harvest `>= 90.0%` exact-`IK14` precision real Bruker `timsTOF` natural-product pseudo-labels at `>= 10%` yield from our deduplicated `516,081`-spectrum unlabelled pool (`287,914` `timsbench_27studies` + `228,167` `piper_timstof`).

We stop at **`0 CU`** and declare **`VERDICT: DROP`** for two independent reasons:

1. **Open-world false-positive failure (`dev04` folds 0–4, `3,370` molecules, `32` `external_check` excluded):**
   - **Protocol A (full PubChem+COCONUT shortlist + `in_coconut` post-filter):** fails the `>= 10%` yield gate across every dataset (`4.2%` `enveda_0_4` [`7/168`], `0.0%` `timsbench` [`0/17`], `1.6%` `gnps_timstof_coconut` [`13/814`], `3.4%` `np_0_4` [`35/1029`]).
   - **Protocol B (COCONUT-only candidate pool, `n_coco >= 2`):** while closed-world precision is high (`97.2%` on `enveda_0_4` at the fold 0–4 diagnostic floor `g2_hybrid >= 0.50`, `min_z_margin >= 0.00`), the **direct open-world FP test** (removing `is_answer == True` from the COCONUT candidate pool so every firing is a false positive on an out-of-COCONUT / novel / banned molecule) shows an open-world FPR of **`9.52%` on `enveda_0_4` (`16/168`)** and **`3.15%` on `all_dev04` (`106/3370`)**. At realistic unlabelled-pool COCONUT hit-rates (`p_in = 0.20 / 0.35 / 0.50`), forecasted open-world precision is only **`61.3% / 76.4% / 84.8%`** using `all_dev04` FPR — and only **`35.0% / 53.3% / 67.3%`** using `enveda_0_4` plant-NP FPR. Even pushing to `g2_hybrid >= 0.70, min_z_margin >= 0.50` collapses `enveda_0_4` TPR below the `10%` gate (`7.1%`, `12/168`) while still failing `90%` open-world precision at `p_in <= 0.35` (`76.0% / 87.2%` with `all_dev04` FPR; `37.5% / 56.4%` with `enveda_0_4` FPR).
2. **Per-shift, per-source multi-decoy IIMN failure (`+7.03`, `+11.05`, `-7.03 Da` decoys):**
   - On `timsbench_27studies` (`287,914` clean spectra across `25` merged files from `12` studies lacking per-injection run IDs), **0/5 partner adducts pass a `<= 10%` decoy/real bar** even after tightening `|ΔRT|` from `2.5 s` down to `0.5 s` (at `2.5 s`: `[M+Na]+` `27.3%`, `[M-H2O+H]+` `31.1%`, `[M+NH4]+` `55.7%`, `[M-2H2O+H]+` `62.6%`, `[M+K]+` `93.3%`; at `0.5 s`: `14.8%` to `66.0%`).
   - On `piper_timstof` (`228,167` clean spectra across `20` true individual runs), `[M+Na]+` (`2.1%` at `2.5 s` / `1.3%` at `1.0 s`), `[M+NH4]+` (`5.0%` / `3.2%`), and `[M-H2O+H]+` (`7.2%` / `4.2%`) pass `<= 10%` decoy/real, whereas `[M+K]+` (`91.2%` / `76.4%`) and `[M-2H2O+H]+` (`53.9%` / `36.3%`) fail.

## 2. Direct Open-World FP Test (`dev04` folds 0–4, recomputed `ens4` & `W13-C1` z-scores)

Reproduced by [`phase1_blind_precision_gate.py`](phase1_blind_precision_gate.py) -> [`phase1_blind_precision_gate.json`](phase1_blind_precision_gate.json). Note that `g2_hybrid_min` is a fold 0–4 diagnostic threshold, not a blind zero-parameter gate.

| Operating Point (Protocol B, `n_coco >= 2`) | `enveda_0_4` CW Yield / IK14 | `combined_3` CW Yield / IK14 | OW FPR (`all_dev04`, `N=3370`) | OW FPR (`enveda_0_4`, `N=168`) | Forecast Prec (`OW_all`) `p_in=0.20 / 0.35 / 0.50` | Forecast Prec (`OW_Env`) `p_in=0.20 / 0.35 / 0.50` |
| --- | --- | --- | --- | --- | --- | --- |
| `g2 >= 0.00, m >= 0.00` | 42/168 (25.0%) / 97.6% | 360/999 (36.0%) / 98.9% | 313 (9.29%) | 24 (14.29%) | 39.3% / 57.8% / 71.2% | 29.7% / 47.4% / 62.1% |
| `g2 >= 0.50, m >= 0.00` | 36/168 (21.4%) / 97.2% | 283/999 (28.3%) / 99.3% | 106 (3.15%) | 16 (9.52%) | 61.3% / 76.4% / 84.8% | 35.0% / 53.3% / 67.3% |
| `g2 >= 0.50, m >= 0.25` | 20/168 (11.9%) / 100.0% | 231/999 (23.1%) / 99.6% | 59 (1.75%) | 8 (4.76%) | 63.0% / 78.5% / 87.2% | 38.5% / 57.4% / 71.4% |
| `g2 >= 0.60, m >= 0.25` | 17/168 (10.1%) / 100.0% | 184/999 (18.4%) / 99.5% | 44 (1.31%) | 8 (4.76%) | 66.0% / 80.7% / 88.6% | 34.7% / 53.4% / 68.0% |
| `g2 >= 0.70, m >= 0.50` | 12/168 (7.1%) / 100.0% | 96/999 (9.6%) / 100.0% | 19 (0.56%) | 5 (2.98%) | 76.0% / 87.2% / 92.7% | 37.5% / 56.4% / 70.6% |

*(At every row above, exact `IK14` precision and `competition_key` precision are identical.)*

## 3. Per-Shift, Per-Source 3-Decoy IIMN Audit (`0 CU`)

Reproduced by [`iimn_cluster_pool.py`](iimn_cluster_pool.py) -> [`iimn_pool_clustering.json`](iimn_pool_clustering.json).

| Source & `|ΔRT|` | Mean 3-Decoy (`+7.03/+11.05/-7.03 Da`) | `[M+Na]+` real (decoy/real) | `[M+NH4]+` real (decoy/real) | `[M-H2O+H]+` real (decoy/real) | `[M-2H2O+H]+` real (decoy/real) | `[M+K]+` real (decoy/real) |
| --- | --- | --- | --- | --- | --- | --- |
| `piper_timstof` (`2.5 s`, 20 runs) | 121.3 | 5,696 (2.1%) | 2,446 (5.0%) | 1,679 (7.2%) | 225 (53.9%) | 133 (91.2%) |
| `piper_timstof` (`1.0 s`, 20 runs) | 44.3 | 3,488 (1.3%) | 1,382 (3.2%) | 1,050 (4.2%) | 122 (36.3%) | 58 (76.4%) |
| `timsbench_27studies` (`2.5 s`, 25 merged files / 12 studies) | 4,591.7 | 16,833 (27.3%) | 8,245 (55.7%) | 14,775 (31.1%) | 7,338 (62.6%) | 4,921 (93.3%) |
| `timsbench_27studies` (`1.0 s`, 25 merged files / 12 studies) | 1,930.0 | 10,593 (18.2%) | 4,578 (42.2%) | 7,923 (24.4%) | 3,371 (57.3%) | 2,487 (77.6%) |
| `timsbench_27studies` (`0.5 s`, 25 merged files / 12 studies) | 915.3 | 6,201 (14.8%) | 2,677 (34.2%) | 4,280 (21.4%) | 1,663 (55.0%) | 1,387 (66.0%) |

## 4. Proposed `pipeline/docs/graveyard.jsonl` Line (9 Keys)

```json
{"id":"w14-t26-iimn-4fam-timstof-05dec","date":"2026-12-05","track":"track3","idea":"Wave 14-3 T26 (E13): Unanimous 4-family Rank-1 consensus (ens4 + GLACIER v2 + FLARE v2 + W13-C1) + co-eluting IIMN multi-adduct neutral-mass locking on the 516k deduplicated unlabelled real Bruker timsTOF pool","verdict":"DROP","evidence":"0-CU dev04 folds 0-4 audit (3,370 mols, 32 external_check excluded, 0 CASMI/sealed_1_3 reads, recomputed shortlist ens4 & W13-C1 z-scores): Protocol A (full shortlist + in_coconut post-filter) fails >=10% yield on all slices (enveda_0_4 7/168=4.2%, timsbench 0/17=0.0%, gnps_timstof_coconut 13/814=1.6%). Under Protocol B (COCONUT pool n_coco>=2), direct open-world FP testing (true answer removed) shows 9.52% enveda_0_4 (16/168) and 3.15% all_dev04 (106/3370) FPR at g2>=0.50/m>=0.00, capping forecasted open-world precision at 61.3%/76.4%/84.8% (all_dev04 FPR) or 35.0%/53.3%/67.3% (enveda_0_4 FPR) for p_in=0.20/0.35/0.50; even at g2>=0.70/m>=0.50 enveda_0_4 TPR drops to 7.1% (<10%) with 2.98% enveda OW FPR. Per-shift 3-decoy (+7.03/+11.05/-7.03 Da) IIMN audit shows 0/5 partner adducts pass <=10% decoy/real on timsbench_27studies even at |dRT|<=0.5s (14.8%-66.0%) because merged study tables lack per-injection run IDs (only Piper [M+Na]+/[M+NH4]+/[M-H2O+H]+ pass at 1.3%-7.2%)","why_failed":"When a novel or banned plant natural product is absent from COCONUT, all 4 neural families unanimously agree on the closest surviving COCONUT regioisomer/analogue with g2_hybrid>=0.50-0.70, producing a 3.15%-9.52% open-world FPR that collapses unlabelled-pool precision below 90%; independently, RT-based IIMN co-elution on timsbench_27studies is dominated by chance matches, likely because its 25 merged files (from 12 studies) lack per-injection run IDs","rule":"Do not harvest unlabelled real timsTOF pseudo-labels via library-free 4-family COCONUT consensus without a verified open-world (answer-absent) FPR <=0.5% on plant NPs, and never propagate RT-based IIMN adduct labels across merged multi-sample study tables lacking per-injection run IDs","ref":"pipeline/results/w14_t26_iimn_4fam_timstof/README.md"}
```
