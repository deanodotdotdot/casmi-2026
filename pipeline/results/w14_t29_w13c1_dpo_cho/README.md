# Wave 14-4 Task Card T29: Reference-Anchored Plackett-Luce / DPO Hard-CHO Post-Training of `W13-C1` (`E11`)

Branch: `exp-w14-t29-w13c1-dpo-cho` | Track: `track3` | **VERDICT: `DROP`** (`2.836 CU` L4 compute on `-s w14-t29-dpo-cho`, VM released cleanly; `0` CASMI reads; `0` `sealed_1_3` reads).

## Hypothesis

Short reference-anchored Plackett-Luce + DPO margin post-training (`3,000` steps, `lr=3e-5`, EMA `0.999`, `lambda_anchor = 0.15 * mean((s_h2 - s_h2_ref)^2)`) of `W13-C1` (`w13c1_subformula_v2_last.pt`) on mined `Tanimoto in [0.50, 0.95)` CHO near-misses (prioritizing `M13` positional `-CH3/-OCH3` and `-OH` edits, blended with `30%` multi-adduct `enveda-180` real `timsTOF` replay and `50%` general `COCONUT` replay, using pre-cached teacher scores with zero live frozen teacher in training) sharpens Places 2–3 CHO ranking without `Enveda natural products` or `TIMS Bench plant standards` drift.

## Outcome & Reason for `DROP`

1. **Offline Slate Mining (`0 CU`, [`mining_manifest.json`](mining_manifest.json)):**
   - Mined **`79,965` train slates** (`15,986` `hard_cho`, `24,000` `e180_replay`, `39,979` `coconut_replay`; mean `4.945` close isomers/slate; `208,347` unique mols) + **`512` held-out CHO val slates** (mean `6.494` close isomers/slate; `3,867` unique mols; `212,214` total unique mols; `5` unsimulable dropped out of `212,224` checked).
   - Measured **`0`** overlap on banned `IK14`, banned RDKit `competition_key`, train/val `IK14` (positives + negatives), and train/val `competition_key` (positives + negatives); `0` CASMI files read.
2. **Colab `1× L4` Training (`-s w14-t29-dpo-cho`, [`cu_ledger.json`](cu_ledger.json), [`train_summary.json`](train_summary.json), [`last.record.json`](last.record.json)):**
   - Pre-cached frozen teacher `(h2_ref, h1_ref)` to compressed `.npz` (`4.0 MB`, `allow_pickle=False`) and trained `2,200 / 3,000` steps (clean wall-limit stop at `2,400 s`) with **ZERO** live frozen teacher model (`3,740.5 s` = `2.836 CU` L4 compute; account delta `5.66 CU` includes concurrent `T28 seedB` on `L4-1` and `T32` on `A100-1`; VM released cleanly).
   - `pipeline/model_health.py` on `last.record.json` exited non-zero: 7/8 module groups adapted `1.32%–8.35%` (`fp_head 0.0835`, `spec_transformer 0.0318`, `mol_proj 0.0247`, `spec_proj 0.0240`, `mol_graphormer 0.0235`, `pair_bias 0.0134`, `peak_embedder 0.0132`), while pretrained `conditioner` moved `0.00745 < 0.01` at `lr=3e-5` (all scalars healthy, all conditioning norms non-zero).
3. **Fast `0-CU` `PG-04` CHO Kill-Gate (`512` held-out `IK14`-disjoint CHO molecules, `3,325` `Tanimoto >= 0.50` pairs):**
   - `best_ema.pt` ([`killgate_cho_pairs_ema.json`](killgate_cho_pairs_ema.json)): `H1` `0.6644 -> 0.7053` (`+0.0409 [+0.0257, +0.0567]`), `H2` `0.8120 -> 0.8328` (`+0.0208 [+0.0090, +0.0328]`), **`h12_75_25`**: `0.8168 -> 0.8304` (**`+0.0135 [+0.0021, +0.0248]`**, below `+0.015` threshold -> `FAIL_KILLGATE`).
   - `last.pt` ([`killgate_cho_pairs_last.json`](killgate_cho_pairs_last.json)): `H1` `+0.0538 [+0.0351, +0.0730]`, `H2` `+0.0187 [+0.0052, +0.0324]`, **`h12_75_25`**: `0.8168 -> 0.8310` (**`+0.0141 [+0.0018, +0.0272]`** -> `FAIL_KILLGATE`).
4. **Standalone `W13-C1` on `Enveda natural products` + `TIMS Bench plant standards` (`0 CU`, [`eval_enveda_timsbench_ema.json`](eval_enveda_timsbench_ema.json)):**
   - Strong standalone improvement on BOTH datasets (`185` molecules, `18,447` shortlist rows, `per_candidate_formula=True`, `infer_missing_adduct=True`):
     - `Enveda natural products` (`n=166`): `H2` MRR `0.3551 -> 0.3982` (**`+0.0431 [+0.0114, +0.0779]`**) / Top-1 `0.1868 -> 0.2410` (**`+0.0542 [+0.0060, +0.1084]`**, `+14/-5`); `H1` MRR `+0.0143`; `75/25` MRR `0.4683 -> 0.4799` (`+0.0116`) / Top-1 `+0.0241` (`+12/-8`).
     - `TIMS Bench plant standards` (`n=17`): `H1` MRR `0.1223 -> 0.2382` (**`+0.1160 [+0.0177, +0.2458]`**, `+12/-4`); `H2` MRR `+0.0223`; `75/25` MRR `0.3153 -> 0.3273` (`+0.0120`, `+8/-5`).
5. **Fixed `dev04_cube` (`334,208` shortlist rows, `0 CU`) via branch-local [`cube_hook.py`](cube_hook.py) (`mask[ctx["short"]] = True`), [`build_ens50_scores.py`](build_ens50_scores.py) (shortlist-only z-score calibration on BOTH `T07` & `T29`), and [`eval_dev04_and_boardsim_dev23.py`](eval_dev04_and_boardsim_dev23.py) ([`dev04_fixed_comparison.json`](dev04_fixed_comparison.json)):**
   - **Shipped `T08_cond` (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `stdR==1.0`, `noref`):**
     - `T29 - T07`: `dev_0_4 +0.0010`, `gnps_0_4 +0.0023`, `dev_pubchem_only +0.0033`, `timsbench 0.0000`, `enveda_cho +0.0001`, **but** `enveda_0_4 -0.0029`, `np_0_4 -0.0017`, `np_cho -0.0030`.
     - `ENS50 - T07`: `dev_0_4 +0.0005`, `gnps_0_4 +0.0012`, `dev_pubchem_only +0.0014`, `enveda_0_4 +0.0003`, `enveda_cho +0.0006`, `timsbench 0.0000`, **but** `np_0_4 -0.0012`, `np_cho -0.0024`.
   - **Uniform `w=0.08` (`noref`):**
     - `T29 - T07`: `dev_0_4 +0.0015`, `gnps_0_4 +0.0019`, `dev_pubchem_only +0.0022`, `timsbench +0.0295`, `np_0_4 +0.0004`, `np_cho -0.0001`, `enveda_0_4 -0.0010`, `enveda_cho -0.0020`.
     - `ENS50 - T07`: `dev_0_4 +0.0013`, `gnps_0_4 +0.0015`, `dev_pubchem_only +0.0012`, `timsbench +0.0295`, `np_0_4 +0.0007`, `np_cho +0.0003`, `enveda_0_4 0.0000`, `enveda_cho 0.0000`.
6. **`boardsim_ac --split dev_2_3` (`0 CU`, `0` `sealed_1_3` reads, `0` CASMI reads, [`boardsim_dev23_t29_vs_t07.json`](boardsim_dev23_t29_vs_t07.json)):**
   - `T08_cond_0.02_0.35`: `T07 = 0.427346`, `T29 = 0.427791` (`+0.000445 [-0.000241, +0.000897]`), `ENS50 = 0.427723` (`+0.000377 [-0.000296, +0.000909]`) — both 95% CIs cross zero.
   - `w0.015_unif`: `T07 = 0.425300`, `T29 = 0.425321` (`+0.000021 [-0.000001, +0.000060]`), `ENS50 = 0.425322` (`+0.000023 [+0.000003, +0.000061]`).
   - `w0.08_unif`: `T07 = 0.424418`, `T29 = 0.424119` (`-0.000299 [-0.001724, +0.000495]`), `ENS50 = 0.424351` (`-0.000067 [-0.000682, +0.000324]`).

**Decision:** **`DROP`**. The `PG-04` CHO kill-gate missed `+0.015`, the `2,200/3,000`-step wall-limit checkpoint failed `model_health.py` (`conditioner 0.745% < 1.0%`), and under shipped `T08_cond (0.02, 0.35)` both `T29` and `ENS50` had CI-crossing `boardsim_ac dev_2_3` deltas (`+0.000445` / `+0.000377`) alongside `dev04_cube` `np_0_4`/`np_cho` dips (`-0.0017/-0.0030` and `-0.0012/-0.0024`). Stopped cleanly without Segment 2 or `sealed_1_3` read.

## Proposed `pipeline/docs/graveyard.jsonl` Line (Exact 9-Key Schema)

```json
{"id":"w14-t29-w13c1-dpo-cho-06dec","date":"2026-12-06","track":"track3","idea":"Reference-anchored Plackett-Luce + DPO hard-CHO post-training of W13-C1 on 80k mined Tanimoto>=0.50 CHO/e180/COCONUT slates with pre-cached teacher scores","verdict":"DROP","evidence":"2.836 CU L4 (2200/3000 steps); PG-04 CHO kill-gate +0.0135 EMA / +0.0141 last (<+0.015); model_health fail conditioner 0.745%<1%; standalone Enveda H2 MRR +0.0431 & TIMS Bench H1 MRR +0.1160; fixed dev04 T08_cond (0.02/0.35) T29-T07 enveda -0.0029, np_0_4 -0.0017, np_cho -0.0030, dev_0_4 +0.0010 (ENS50 enveda +0.0003, np_0_4 -0.0012, np_cho -0.0024); boardsim dev_2_3 T08_cond T29 +0.000445 [-0.000241,+0.000897] & ENS50 +0.000377 [-0.000296,+0.000909] (both CIs cross 0)","why_failed":"Short lr=3e-5 DPO post-training sharpened standalone W13-C1 H1/H2 strongly on close isomers, but shifted GNPS/PubChem-only up (+0.0023/+0.0033) while slightly softening annotated NP/CHO synergy under T08_cond (-0.0017/-0.0030), leaving boardsim dev_2_3 non-significant, missing the +0.015 kill-gate, and leaving pretrained conditioner below the 1% rel_l2 health gate","rule":"Always use exact mask[ctx['short']]=True in dev04 cube hooks and shortlist-only z-scoring in ensembles; do not ship single-checkpoint DPO post-training of W13-C1 when T08_cond dev_2_3 CI crosses 0 and annotated NP/CHO dips","ref":"pipeline/results/w14_t29_w13c1_dpo_cho/README.md"}
```
