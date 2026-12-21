# W16-1A: Stage-2 Reach pools with F7-AnaCross and MA-1A-Joint-Rxn (gate for T20)

**Verdict: INCONCLUSIVE (not kept). GO/NO-GO for Phase 1B (T20 2-hop SMIRKS): NO-GO through this Stage-2 placement.**

The question was whether two installed neural scores, used as features of the nested Stage-2 Reach ranker, would
lift true novel structures above decoys in the Reach pools ("the decoy wall"). Both models were scored on every
Reach-pool candidate of the 3,358 dev04 molecules (folds 0 to 4) and of `boardsim_ac dev_2_3`. Then four arms
(Base, +MA-1A, +F7-AnaCross, +Both) were fitted in a strictly nested, cluster-disjoint 5-fold OOF on two bases:
`w15_ma1a_cv2_0492` and the clean `0.492` (`flare_v1` kept; coordinator #77).

- **F7-AnaCross separates candidates better inside the pools.** On dev04 Cond B (1,481 pools with the answer),
  AUROC goes from 0.948 (Base) to 0.959 and Top-1 from 0.680 to 0.711. On boardsim Tier 3B (140 pools), AUROC goes
  from 0.836 to 0.869 and Top-1 from 0.557 to 0.600 (cv2 base) or 0.621 (clean base). The feature alone
  (`ana_pot_poolz`) has a Tier 3B AUROC of 0.751.
- **That separation does not reach the board.** On boardsim dev_2_3, every arm is at or below the Base arm:
  m6_sub1_calibrated −0.00046 (+AnaCross) and −0.00031 (+Both) on the cv2 base, and −0.00035 and −0.00021 on the
  clean base. Class 3B, the target class, falls significantly on the cv2 base (+AnaCross −0.00304, interval −0.0113
  to −0.0004).
- **dev04 is mixed.** On the cv2 base, +Both gets a judge KEEP (np_annotated ΔNet@25% +0.0013, interval +0.0006 to
  +0.0020). But Enveda natural products alone is +0.0007 (interval −0.0010 to +0.0025), and +AnaCross alone is a DROP
  (TIMS Bench −0.0018). On the clean base, every arm is INCONCLUSIVE. The board forecast must come from Enveda natural
  products and TIMS Bench plant standards, and neither clears zero.
- **MA-1A-Joint-Rxn Reach-pool features are a dead end.** On the cv2 base they are a DROP (Enveda −0.0010, interval
  −0.0021 to −0.0001; boardsim −0.00027). On the clean base they are INCONCLUSIVE with boardsim −0.00052
  (interval −0.0010 to −0.0002). In the pools, `ma1a_h2` reaches only AUROC 0.56 on Tier 3B.
- **Guards held everywhere.** `H_top1 == 0.0000` on boardsim. There are 0 rank-1 flips against the shipped list on
  all 8,000 boardsim records and on every dev04 Cond A and Cond B query, so Enveda + TIMS Bench Cond A harm is 0.
  The shipped list replayed from my records matches `boardsim_ac` exactly (0 of 8,000 records differ) on both bases.
- **Spend:** about 2.1 CU real (T4). Details are under "GPU run and compute units" below.

## Why the pool gain does not reach the board (hypothesis, not tested)

The rank-1 guard fixes place 1 of every arm to the shipped list's place 1, and the policy allows at most 2 generated
rows in the top 25. Most of the pool gain is a Top-1 gain (Tier 3B pool Top-1 +4.3 to +6.4 points). Under the guard, a
true novel that the arm would put first can reach place 2 at best. The board MRR therefore sees almost none of the
pool gain. Meanwhile the extra AnaCross features move decoys within places 2 to 25, which costs a little on Class 3B. I
did not run an unguarded arm, because `H_top1 == 0.0000` is a hard requirement (graveyard #127).

## GO/NO-GO for Phase 1B (T20 2-hop SMIRKS)

**NO-GO for T20 through this Stage-2 Reach placement.** T20 would add 2-hop novels to the same pools, so it needs a
discriminator that turns pool separation into board MRR under the rank-1 guard. This experiment shows that the best
available discriminator (`p_ana`, Tier 3B pool AUROC 0.869) does not do that. Class 3B board MRR fell on both bases.
Adding more generated candidates to these pools would add more decoys to the same guarded ranking.

What would change the answer:
- a placement where a confident novel can take place 1 without breaking `H_top1 == 0.0000`, for example an isolated
  trigger on queries that are not promoted (the design in coordinator #29);
- or a generator whose hits are not already in these pools, judged first on generation recall (Big Swing #1).

For that later work, `p_ana` remains the best within-pool scorer measured here. Its records are the Stage-2
discriminator benchmark the coordinator asked for (#26).

## Results

Each table row is an arm minus the Base arm of the same base (the same nested ranker without the new features).
Intervals are 95% paired bootstraps over clusters (boardsim) or molecules (dev04). Source tables:
[`results_tables.md`](results_tables.md), numbers: [`results_summary.json`](results_summary.json).

### boardsim_ac dev_2_3 (20 boards × 400, 468 clusters)

| Base | Arm | m6_sub1_calibrated | m6_joint | overall | C1 | C2A | C2B | C3A | C3B | H_top1 |
|---|---|---|---|---|---|---|---|---|---|---|
| cv2_0492 | +MA-1A | −0.00027 [−0.0006, −0.0000] | −0.00028 | −0.00029 | +0.00005 | +0.00002 | +0.00009 | −0.00054 | −0.00130 [−0.0035, −0.0004] | 0.0000 |
| cv2_0492 | +AnaCross | −0.00046 [−0.0029, +0.0003] | −0.00046 | −0.00048 | +0.00005 | +0.00014 | +0.00008 | −0.00034 | −0.00304 [−0.0113, −0.0004] | 0.0000 |
| cv2_0492 | +Both | −0.00031 [−0.0017, +0.0004] | −0.00031 | −0.00032 | +0.00005 | +0.00017 | +0.00011 | −0.00054 | −0.00175 [−0.0060, −0.0002] | 0.0000 |
| clean_0492 | +MA-1A | −0.00052 [−0.0010, −0.0002] | −0.00052 | −0.00055 | +0.00000 | +0.00000 | −0.00004 | −0.00163 | −0.00109 | 0.0000 |
| clean_0492 | +AnaCross | −0.00035 [−0.0023, +0.0003] | −0.00035 | −0.00036 | +0.00000 | +0.00000 | −0.00004 | −0.00064 | −0.00140 | 0.0000 |
| clean_0492 | +Both | −0.00021 [−0.0015, +0.0003] | −0.00020 | −0.00022 | +0.00005 | +0.00002 | +0.00002 | −0.00032 | −0.00109 | 0.0000 |

For reference, the Base arm against the shipped list: cv2 base +0.00044 [−0.0006, +0.0038], clean base +0.0000.

### dev04, `judge.py lao` (each arm against the Base arm, noref; twins agrees to ±0.0001)

| Base | Arm | judge | np_annotated | enveda_0_4 | timsbench | dev_pubchem_only | dev_0_4 | Cond A harm |
|---|---|---|---|---|---|---|---|---|
| cv2_0492 | +MA-1A | DROP | −0.0002 | −0.0010 [−0.0021, −0.0001] | +0.0012 | −0.0003 | −0.0001 | 0 |
| cv2_0492 | +AnaCross | DROP | +0.0009 [+0.0002, +0.0016] | +0.0008 [−0.0008, +0.0027] | −0.0018 [−0.0055, +0.0000] | +0.0001 | +0.0007 | 0 |
| cv2_0492 | +Both | KEEP | +0.0013 [+0.0006, +0.0020] | +0.0007 [−0.0010, +0.0025] | +0.0012 [+0.0000, +0.0037] | +0.0003 | +0.0008 | 0 |
| clean_0492 | +MA-1A | INCONCLUSIVE | −0.0001 | −0.0004 | +0.0000 | −0.0002 | +0.0000 | 0 |
| clean_0492 | +AnaCross | INCONCLUSIVE | +0.0004 | −0.0005 [−0.0026, +0.0016] | −0.0001 | +0.0002 | +0.0006 | 0 |
| clean_0492 | +Both | INCONCLUSIVE | +0.0006 | −0.0009 [−0.0030, +0.0011] | −0.0001 | +0.0001 | +0.0006 | 0 |

Values are ΔNet@25%. The TIMS Bench plant standards set has 17 molecules, and its changes come from 1 molecule.

### Within-pool scores (Reach novels only; AUROC / AP / Top-1)

| Pools | Base `p_base` | `p_ma1a` | `p_ana` | `p_both` | `ana_pot_poolz` alone | `ma1a_h2_poolz` alone | shipped `p_shipped` |
|---|---|---|---|---|---|---|---|
| dev04 Cond B, 1,481 pools (cv2) | 0.948 / 0.671 / 0.680 | 0.948 / 0.671 / 0.685 | 0.959 / 0.699 / 0.711 | 0.959 / 0.699 / 0.712 | 0.818 / 0.259 / 0.377 | 0.717 / 0.095 / 0.153 | 0.946 / 0.655 / 0.687 |
| dev04 Cond B, Enveda + TIMS, 148 pools (cv2) | 0.986 / 0.871 / 0.885 | 0.986 / 0.874 / 0.885 | 0.989 / 0.872 / 0.878 | 0.989 / 0.877 / 0.878 | 0.832 / 0.262 / 0.378 | 0.773 / 0.118 / 0.243 | 0.981 / 0.854 / 0.865 |
| boardsim Tier 3B, 140 pools (cv2) | 0.836 / 0.433 / 0.557 | 0.822 / 0.430 / 0.557 | 0.869 / 0.436 / 0.600 | 0.862 / 0.432 / 0.600 | 0.751 / 0.204 / 0.329 | 0.528 / 0.056 / 0.043 | 0.848 / 0.477 / 0.571 |
| boardsim Tier 3B, 140 pools (clean) | 0.836 / 0.450 / 0.557 | 0.822 / 0.439 / 0.557 | 0.869 / 0.454 / 0.621 | 0.861 / 0.451 / 0.607 | 0.751 / 0.198 / 0.329 | 0.527 / 0.056 / 0.043 | 0.844 / 0.478 / 0.571 |
| boardsim Class 3A, 306 pools (cv2) | 0.889 / 0.362 / 0.471 | 0.882 / 0.370 / 0.454 | 0.904 / 0.392 / 0.556 | 0.900 / 0.395 / 0.546 | 0.764 / 0.195 / 0.337 | 0.578 / 0.048 / 0.075 | 0.891 / 0.361 / 0.474 |

Top-1 counts ties fairly: when several rows share the best score, it is the mean hit rate over them.

## What was run

- **Reach-pool scoring.** MA-1A-Joint-Rxn h2 and h1 with T07 flags on 90,709 pool rows
  ([`score_reach_ma1a.py`](score_reach_ma1a.py), [`reach_ma1a_receipt.json`](reach_ma1a_receipt.json)).
  F7-AnaCross with 2 seeds and strict exclusions (self, the shortlist, every Tier 3B congener at Tanimoto ≥ 0.72),
  giving raw potential, pool z-score and novel minus best-known potential over 6 evaluation variants
  ([`score_reach_anacross.py`](score_reach_anacross.py), [`reach_anacross_receipt_main.json`](reach_anacross_receipt_main.json)):
  441,852 rows, of which 440,424 have at least one allowed relative.
- **Nested OOF.** [`run_reach_oof.py`](run_reach_oof.py): outer 5 folds, inner 4 folds on the outer-training folds,
  cluster-disjoint at τ 0.72. 25 models per arm. The policy for each (arm, fold) is chosen on m6_sub1 from
  inner-model probabilities. Monotone +1 constraints apply to the positive-evidence features, the rank-1 guard holds,
  and there are at most 2 generated rows in the top 25. Reports:
  [`nested_oof_report_cv2_0492_all.json`](nested_oof_report_cv2_0492_all.json),
  [`nested_oof_report_clean_0492_all.json`](nested_oof_report_clean_0492_all.json). The earlier two-arm runs
  ([`nested_oof_report_base_ma1a.json`](nested_oof_report_base_ma1a.json),
  [`nested_oof_report_clean_base_ma1a.json`](nested_oof_report_clean_base_ma1a.json)) give the same Base and
  +MA-1A numbers.
- **Checks before GPU.** Potential parity between the packer and the first script: max |Δ| 1.8e-7
  ([`pack_parity.json`](pack_parity.json)). Sharded scoring parity: max |Δz| 6e-7, P3 blind 0.0
  ([`shard_parity.json`](shard_parity.json)). Sidecar digest refusals ([`recon_digest_check.json`](recon_digest_check.json)).
  Launcher budget logic ([`launcher_check.json`](launcher_check.json)). Out-of-memory retry
  ([`oom_retry_check.json`](oom_retry_check.json)).
- **Not run:** the real-only versus all-relatives ablation (optional, "if fast"). It needs a second packing (about
  70 min CPU) and a second GPU segment. Peer W16-4A (`w16-anacross-audit`) runs that exact comparison on the
  shortlist.

## GPU run and compute units

The coordinator approved the run in #7, #26, #104 and #111. All attempts ran under `launch_colab.sh` (outer `timeout`
and an EXIT trap with `colab stop`). Records: [`colab_cu_ledger.jsonl`](colab_cu_ledger.jsonl),
[`colab_launch_result.json`](colab_launch_result.json), [`colab_remote_meta.json`](colab_remote_meta.json).

| # | When (7 Dec, local) | What happened | Own GPU time |
|---|---|---|---|
| 1 | 22:17 | L4 503; the T4 plan had not seen the booked L4 attempt, so the cumulative guard refused it (fixed: plan per attempt) | 0 |
| 2 | 22:21 | L4 503; T4 allocated, upload into the missing `/content/w16ana/` folder failed | T4 45 s |
| 3 | 22:26 | T4 allocated, same upload failure; I stopped the launcher during the next L4 request (released, 14.5 s) | T4 53 s |
| 4 | 22:28 | T4, same upload failure with 1 upload worker; I stopped the launcher 4 s into the next L4 request | T4 164 s, **orphaned L4** |
| 5 | 22:32 | T4, same upload failure with 4 MB parts; root cause found: run_colab_job creates no folder before uploads | T4 547 s |
| 6 | 22:43 | T4; uploads fine; the first shard ran out of the T4's 14.6 GB at 2,048 units per batch | T4 166 s |
| 7 | 22:50 | L4 503, then T4: both seeds complete in 3,653 s remote (about 1,150 jobs/s per checkpoint, 1,024 units per batch) | T4 3,836 s |

- **Real spend:** my T4 sessions ran 4,809 s in total, which is 1.60 CU at 1.2 CU/h. The orphaned L4 from attempt 4
  ran from 22:31:42 until the coordinator stopped it, at most about 0.5 CU at 2.73 CU/h. **Total about 2.1 CU.**
- **What the ledger says:** run_colab_job books each attempt as the change in the whole account's balance. Other
  workers' A100, H100 and L4 sessions ran at the same time, so the ledger sums to 13.49 CU. The raw ledger was
  not edited. Its last entry alone books 11.7 CU for a 64-minute T4 session.
- **The orphan, and my mistake:** I sent SIGTERM to the launcher while its L4 assign request was still in flight. The
  VM came up, but my session config never recorded it, so `colab stop -s w16-ana` answered "not found". I then
  misread the account listing as another worker's session. Rule I follow now: never interrupt an allocation; if I
  must, list the account's sessions and stop any VM that appeared during the attempt.

## Projected Kaggle 2× T4 runtime (25 to 40 novels per molecule)

Measured here: 27.0 Reach novels per dev04 molecule and 104 AnaCross jobs per molecule per evaluation variant (the
pack has 6 variants; the hidden run needs 1). T4 scores about 1,150 jobs per second per checkpoint.

- **GPU, 2 checkpoints:** 104 × 2 / 1,150 = 0.18 s per molecule on one T4, so 0.09 s on 2× T4. At 25 to 40 novels
  per molecule, that is 0.08 to 0.13 s per molecule, or **about 1.5 to 2.5 minutes per 1,000 molecules.**
- **CPU packing (reference search and contexts):** the uncontended chunks took 960 to 1,064 s per 839 molecules for
  all 6 variants on 4 processes, which is about 1.2 s per molecule. One variant should need about one sixth of that.
  So expect about **3.5 to 5.5 minutes per 1,000 molecules on Kaggle's 4 CPUs**, and at most about 20 to 35 minutes
  if the per-variant cost does not scale down.
- **Fixed costs:** load the 2 checkpoints (2 × 77 MB) and the reference structures (274,785 structures, about 3 s).

## Disclosures

- **CASMI folder listing (earlier in this session).** A file glob listed file names inside CASMI run folders. No
  file was opened or read, and no number from them was used. This experiment reads no CASMI, `sealed_1_3` or
  external-check data. Every receipt has `casmi_files_read == 0`.
- **`external_check_read: true` in the pack receipts** ([`pack_receipt_main_chunk0of4.json`](pack_receipt_main_chunk0of4.json)
  and the other three). The read guard sets this flag because `ref_structs_v1.parquet` has no query-ID columns to
  filter on. It is not a read of external-check queries (reviewer #21 advisory). The finalize receipt has
  `external_check_read: false`.
- **The Tier 3B exclusion is a superset.** The packer searches the whole reference, while boardsim searches only the
  shortlist. On 40 answers it excluded 39 more keys than `compute_congener_exclusions(regime="tier3b",
  tau_cluster=0.72)`, all identical structures (RDKit Tanimoto 1.0), and it never missed a boardsim key
  ([`pack_parity.json`](pack_parity.json)).
- **Code changes after the pre-GPU review**, each disclosed to the coordinator before use:
  - the scorer runs checkpoint-first, so a timeout keeps at least one seed per molecule;
  - plans are computed per attempt;
  - uploads go to flat `/content` paths;
  - the batch size is adaptive on out-of-memory;
  - the #104/#111 ledger caps, with a per-GPU real-spend bound (`--max-real-cu`).
- **Session token in local logs.** The Colab client printed a short-lived tunnel token into my scratchpad launch
  logs during upload retries. Those logs are not committed. The committed launch records were checked for tokens.
- **`n_relatives` is uncovered** for the 1,428 rows without an allowed relative (40 NaNs and 1,388 zeros in the saved
  parquet). The OOF runner treats all 1,428 as 0, and their `ana_covered` is 0.

## Proposed changes for the integrator

- **`HISTORY.md`:** "W16-1A (7 Dec): F7-AnaCross and MA-1A-Joint-Rxn as Stage-2 Reach-pool features in a nested OOF
  ranker, on cv2_0492 and clean 0.492. Pool separation improved (Tier 3B AUROC 0.836 → 0.869), but the board did not
  move (m6_sub1 −0.0002 to −0.0005; Class 3B down on cv2). INCONCLUSIVE, not kept. T20 NO-GO through this
  placement. About 2.1 CU real."
- **`CURRENT.md`:** no change.
- **Graveyard:** one line added for the MA-1A Reach-pool features (`w16-1a-ma1a-reach-pool-08dec`).

## Files

Scripts:
- [`score_reach_ma1a.py`](score_reach_ma1a.py): MA-1A pool scoring.
- [`score_reach_anacross.py`](score_reach_anacross.py): AnaCross packing, local scoring and finalize.
- [`colab_score_anacross.py`](colab_score_anacross.py) and [`launch_colab.sh`](launch_colab.sh): the GPU stage.
- [`run_reach_oof.py`](run_reach_oof.py): the nested OOF.
- [`summarize.py`](summarize.py): the tables.

Checks: `check_pack_parity.py`, `check_shard_parity.py`, `check_recon_digest.py`, `check_launcher.py` and
`check_oom_retry.py`, each with its JSON record.

The judge records are the `judge_lao_w16_*` files.
