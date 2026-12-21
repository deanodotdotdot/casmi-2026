# W16 Big 1B-SYM: condition-symmetric two-hop pools for the Class 3 placer

**Verdict: INFRA.** This run builds two-hop candidate pools for all five Class 3 placer conditions on the canonical
`boardsim_ac dev_2_3` primary pool (1,175 queries). The Big 1C placer can now use the two-hop source in both the
in-database conditions and the Class 3 conditions. Before, its `check_source_symmetry` step dropped that source,
because Big 1B had made pools for `B_tier3b` only. The pools reproduce Big 1B's archived `B_tier3b` result exactly.
No placer, ranking or board reading is made here.

Pools: `build/w16_big1b_sym_pools/twohop_sym_pools_dev23.parquet` (5.8 MB, 153,895 rows, Top-100 per query and
condition, `in_top25` flag). Answer labels are kept apart in `build/w16_big1b_sym_pools/twohop_sym_eval_dev23.parquet`.
Paths, sizes and SHA-256 are in `results.json`.

## Results

Blind Top-3 formulas; rank after the H1 + MA-1A H2 rerank. "Reach" is the one-hop Reach live pool of the same
condition, from the placer's own replay. "Net-new" means the two-hop pool has the answer and Reach does not.
The intervals are 95% cluster-bootstrap intervals in percentage points.

| Condition | Dataset (dev_2_3) | N | Hit@12 / 25 / 50 / 100 | Reach | Union@100 | Net-new@25 | Net-new@100 [95% CI] |
|---|---|---:|---|---:|---:|---:|---|
| B_tier3a (Class 3A, answer deleted) | boardsim dev_2_3 | 1175 | 237 / 262 / 280 / 287 | 467 | 531 | 54 | 64 (5.45 pp [3.54, 6.94]) |
| B_tier3a | Enveda natural products | 105 | 60 / 63 / 68 / 69 | 84 | 89 | 4 | 5 (4.76 pp [0.98, 9.52]) |
| B_tier3a | TIMS Bench plant standards | 13 | 7 / 7 / 7 / 7 | 10 | 11 | 1 | 1 (7.69 pp [0.00, 23.08]) |
| B_tier3b (Class 3B, cluster deleted) | boardsim dev_2_3 | 1175 | 163 / 177 / 185 / 187 | 272 | 348 | 71 | 76 (6.47 pp [4.92, 8.29]) |
| B_tier3b | Enveda natural products | 105 | 49 / 51 / 53 / 54 | 51 | 68 | 15 | 17 (16.19 pp [9.43, 23.64]) |
| B_tier3b | TIMS Bench plant standards | 13 | 6 / 6 / 6 / 6 | 7 | 10 | 3 | 3 (23.08 pp [0.00, 46.15]) |

The Enveda and TIMS Bench rows are the dev_2_3 subsets (105 and 13 molecules). Big 1B's "+27 Enveda / +6 TIMS"
came from all dev04 anchors (168 and 17), including anchors in sealed clusters. Those anchors are not in this cohort.

**Parity with Big 1B (`B_tier3b`).** Hit@100 is 187/1,175, Reach is 272 and net-new is 76, as in the archive. The
ranked Top-100 lists are identical for 1,174/1,175 queries, with the same scores (difference 0.0). The Hit@25/50/100
flags are identical for all 1,175. The one different list (`ev-5717110a8b9dab51`) is a query whose blind formulas
changed (see below). The Reach flags agree with Big 1B's baseline for all 1,175 queries, for both Class 3A and 3B.

**Answer in Cond A pools: 0** of 3 × 1,175. In the A conditions the answer is in the formula index, so the beam's
known-key filter removes it, as it does for any known structure.

## Symmetry and leakage audit (`sym_audit.json`)

- **Mean per-row values on the Top-25 rows** (Cond A / B_tier3a / B_tier3b): `gen_h1_z` 0.507 / 0.510 / 0.502,
  `gen_h2` 0.875 / 0.876 / 0.874, `parent_modcos` 0.708 / 0.709 / 0.697, `edit_hops` 1.823 / 1.812 / 1.823,
  `min_parent_rank` 10.80 / 10.68 / 11.17, `n_routes` 1.40 / 1.46 / 1.41.
- **Pool sizes:** mean generated per query is 32.2 (A_twins), 32.4 (B_tier3a) and 30.3 (B_tier3b). The median is
  8 or 9. Queries with a non-empty pool: 778, 783 and 759.
- **Can a pool alone tell Cond A from Class 3?** On the best 12 rows of each episode (the placer's `m_other`), the
  AUC of each per-query mean is between 0.47 and 0.54 for every feature and for the pool size. With the answer
  rows removed, every AUC is between 0.47 and 0.53. The largest raw value (`n_routes`, 0.54 for A vs B_tier3a)
  drops to 0.50. So the small difference is the answer row itself: answer rows have more routes (4.7 against 1.4),
  better parent ranks (4.6 against 11.4) and higher `gen_h1_z` (1.28 against 0.20). That is the spectral evidence
  the placer must learn; it is not a source shortcut.
- **Shared beam runs.** A run is shared when a query's conditions have identical formulas, parents and known-key
  filter: 2,810 distinct runs serve 5,875 episodes. A_twins and A_noref share every run (1,175). A_twins and
  A_unannot share 1,161 runs. A_twins shares 201 runs with B_tier3a and 139 with B_tier3b. The A_twins and B_tier3a
  Top-25 pools are identical for 905 queries; they differ only where the answer or a deleted key enters.
- The pool parquet has no answer, cluster, fold or similarity-to-answer column. The loader `sym_pools.placer_pools()`
  returns only the 11 `PluginCandidate` fields. All 68,659 Top-25 rows load through Big 1C's real
  `PluginCandidate.from_mapping`, each with 8 scores (`formula_llr`, `gen_h1_z`, `gen_h2`, `parent_modcos`,
  `parent_n_matched`, `n_routes`, `min_parent_rank`, `edit_hops`). Every row has every field, so there is no
  mask-bit difference between answer rows and other rows.

## Method

Each condition's inputs come from the Big 1C replay (`replay_vendored.py`, an unchanged copy of
the Big 1C replay module (`c3_placer` package, `replay.py`) at commit `436fc528` on the Big 1C branch). The profile is `w15_0492_anacross` with
`batch_delta_net=False`.

1. **Blind Top-3 formulas** of each condition: the condition's surviving known rows, grouped by formula and ranked by
   formula LLR. Cond A formulas equal Big 1B's archived formulas for all 1,175 queries (checked against Big 1B's
   mixed formula cache during the disclosed parity cross-check; B_tier3b formulas equal Cond A formulas for 1,171
   queries). After deletion, 3 B_tier3a and
   4 B_tier3b queries lose a formula, because all its known rows were deleted. Big 1B kept that formula, because it
   ranked formulas before deletion. A formula that only the deleted answer supports tells the generator where the
   answer is. This run drops it. Hits do not change.
2. **Parents:** the `parent_topk.parquet` hybrid Top-50 of the neural-editor retrieval. The A conditions and
   B_tier3a use the Tier 3A list; B_tier3b uses the Tier 3B list. Parents in the condition's own known shortlist
   are removed. The survivors are renumbered 1..25, so no condition shows rank gaps. Big 1B's archived parents are
   exactly this table's ranks 1..25 for both lists. All Tier 3B parents have Tanimoto < 0.72 to the answer
   (maximum 0.7195). No parent is a protected key.
3. **Known-key filter:** the full formula index of each blind formula, minus the condition's deletion set. A deletes
   nothing. B_tier3a deletes the answer keys. B_tier3b deletes the T >= 0.72 congener set over the formula index,
   plus the context's Tier 3B set, as in Big 1B. The worker receives only `known - deleted`. That gives the same
   products as Big 1B's `in known and not in deleted` test, without passing the answer as a separate input.
4. **Beam and scoring:** `sym_pools.generate` is Big 1B's `search.generate` line for line. It adds two bookkeeping
   fields that never change the product set: `n_routes`, and `best_parent_key`, the parent of `min_parent_rank`,
   which gives `parent_modcos` and `parent_n_matched`. Scoring is as in Big 1B: H1 z-score per formula plus the
   frozen formula-LLR weight, then Top-100, then MA-1A Joint H2. The combined score is
   `0.45·H1z + 0.55·H2z + w·formula_llr`. `gen_h2` is the raw H2 value, as in Big 1C's Big 1B reader.
   H1 encodings were taken from Big 1B's cache. A fresh recomputation of 12 sampled queries matched exactly
   (maximum difference 0.0). Four missing encodings were computed.

Runtime: prepare 140 s; generation 1,135 s on 3 worker processes plus 1 scoring process. Peak RSS was 4.4 GB.
Everything ran on CPU at `nice -n 10` with single-thread math. 0 CU.

## Limitations

- **Answer outside the A shortlist.** `parent_topk` removed the answer's own IK14 and the original cube shortlist from
  both parent lists before ranking. In the A conditions the answer is in the known table for 1,083/1,175 queries.
  It is in the shortlist for 1,025 (A_twins and A_noref) and 1,034 (A_unannot). In the remaining 150 (141)
  queries, the Cond A parent list excludes the answer only because it is the answer. On the hidden board, an
  in-database answer outside the shortlist could be retrieved as a parent. The Top-50 table cannot restore it.
  This makes Cond A slightly less answer-adjacent than real in-database queries. The effect is small, because the
  answer as a parent cannot produce itself.
- In the 92 queries where the answer is not in the Cond A candidate table, it is still in the formula index.
  The pools therefore still exclude it (answer in Cond A pools: 0).
- B_tier3b pools may contain deleted congeners (same formula, T >= 0.72), and B_tier3a pools may contain the
  answer. Each condition's known index does not hold these keys. The placer's dedup against the condition's known
  rows lets them through. This is the intended difference between conditions.
- This run builds generation inputs only. The admission head, placement and any board forecast belong to Big 1C.

## Read boundary (`read_guard.json`)

**Pool construction (`prepare` and `generate`) and the default `report.py` read no sealed-cluster candidate, score,
pool, parent or spectrum row.** The first parity cross-check did read sealed-cluster records; see below.

- **Pool construction.** The cohort comes from the board manifest. Clusters are split over its 2,508 dev04 structure
  rows, as in every `boardsim_ac` run. `guard.dev_ids` is set to the 1,175 cohort ids before `BoardSimContext` opens
  anything. Every cube, channel, Reach pool, W13-C1 score, spectrum and parent read carries the `molecule_id`
  predicate. The context asserts that its cube rows and molecules are a subset of the cohort. The seeded H1
  encodings are per-molecule files, opened for cohort ids only. Two reads are wider than the cohort, and neither
  holds candidate, score or spectrum rows: the dev04 molecule-id list (3,370 ids) and the manifest itself. The
  manifest is outside the guard's protected roots, so it is not in the guard's receipt.
- **Default report.** It reads this run's own build outputs (cohort only) and the saved `archive_parity.json`, under
  `ReadGuard` (`read_guard_report.json`).
- **Parity cross-check (disclosed exception).** Big 1B's archive `generation_spectral.jsonl.gz` is mixed: it also
  holds dev04 anchor molecules of sealed clusters. The first cross-check (`report.py` at `1a2565c2`, and inline
  development checks) deserialized every archive record, including Top-100 candidates and scores, before filtering
  to `in_dev23`. It also loaded Big 1B's mixed-cohort formula cache (`cache/formulas.json`, in the Big 1B
  worktree). Those reads fed no pool, parent, score or formula of this run. The parity numbers in this README come
  from that cross-check and are saved in `archive_parity.json`. **Zero sealed-cluster reads is not claimed for this
  cross-check.** The default report no longer opens the archive or the formula cache. `--archive-parity` recomputes
  the record; it decompresses the whole archive but parses only cohort lines.

Across all stages: 0 CASMI files, 0 `sealed_1_3`-path reads and 0 external-check rows. The cohort has 0 overlap
with `identity.load_protected()`. Both neural checkpoints pass `pipeline/model_health.py`
(`w13c1_subformula_v2/last.record.json` and `w15_ma1a_joint_rxn_ema.record.json`).

## Reproduction

```bash
E="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1"
env $E nice -n 10 .venv/bin/python -I pipeline/results/w16_big1b_sym_pools/sym_pools.py prepare
env $E nice -n 10 .venv/bin/python -I pipeline/results/w16_big1b_sym_pools/sym_pools.py generate --workers 3
env $E nice -n 10 .venv/bin/python -I pipeline/results/w16_big1b_sym_pools/report.py   # add --archive-parity to re-read the mixed archive
env $E nice -n 10 .venv/bin/python -I -m pytest -q pipeline/results/w16_big1b_sym_pools/test_sym_pools.py -p no:cacheprovider
```

`generate` resumes from `runs.jsonl.gz`. Two inputs come from other worktrees. `parent_topk.parquet` comes from the
neural-editor worktree's `build/`. The H1 encodings are seeded from the Big 1B worktree's cache, and are recomputed
when that cache is absent.

## For Big 1C

```python
from pipeline.results.w16_big1b_sym_pools.sym_pools import placer_pools
pools = placer_pools()                       # {(dataset, molecule_id, condition): [rows, best first]}
other = {"twohop": pools.get((ds, mid, cond), [])}   # the SAME condition as the episode
```

## Integrator proposals

No `CURRENT.md` change. Proposed history note: condition-symmetric two-hop pools on dev_2_3 (0 CU). B_tier3b Hit@100
is 187/1,175, with 76 net-new over one-hop Reach and exact Big 1B parity. B_tier3a Hit@100 is 287/1,175, with 64
net-new. Pool-only condition-separation AUC is 0.47–0.53 with answer rows removed. The answer is never in a Cond A
pool. Proposed `pipeline/docs/graveyard.jsonl` change: none, since this is infrastructure and not a dead end.
