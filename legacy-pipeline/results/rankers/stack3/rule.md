# The rule of stack3 (written and committed before any stacked run, tier-1 read or CASMI read of this branch)

Branch `rankers-stack3`, from `main` at `952f01f`, 4 November 2026. Three gains read positive against S1 on the CASMI 2022
new molecules, each with its interval above zero, and are of different kinds (`results/rankers/casmidiag/README.md`):
the structure prior (P, `merge_rerank_combined3_regroup_top300_poolstruct`, +0.031), the b75 ranker (S1's recipe on the
`final30B75` tables, +0.0245) and glacier2 (+0.0124). None has been stacked with another. This branch builds the one
candidate that holds all three and reads it once on the dev set, under the rule below, and once on CASMI.

## The candidate (one stacked run)

**C** = `combined3_regroup_top300_b75_poolstruct_glacier2`, S1's recipe on the b75-tagged tables with glacier2 and
poolstruct appended:

```
rankers/stack.py --scorers frag2 glacier glacier2 analogue poolstruct --keep-ids build/rankers/regroup/dev_glacier_clean.txt \
    --top 300 --tag b75 --max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20 \
    --label combined3_regroup_top300_b75_poolstruct_glacier2 --oof-dir build/rankers/stack3 --export
```

S5's setting (rank:ndcg, 2:1, variant A, depth 4, min_child_weight 10), frag2's per-fold loss tables for the tier-2
out-of-fold rows. The export is moved to `build/rankers/stack3/models/` (it ships only if registered). One run, nothing
tuned on a read.

**Its inputs**, built first (score tables are not reads): the score tables of poolstruct and glacier2 on the five b75
tables (`build/merge/rerank_{t1,t1_retier,t1_retier_resample,t2,t2_retier_resample}_top300_b75.parquet`), through
`rankers/score.py --scorer <s> --tier ... --top 300 --tag b75`: poolstruct on every row (it reads each list's tier from the
table, `MoleculeInput.tier_b`), glacier2 at G 100 with tier 2 restricted to the 699 GLACIER-clean molecules as glacier's
and glacier2's tier-2 tables are; glacier2's new simulations (the [M+K]+ and negative-only [M+H]+ pairs the b75 lists
need) made first by `rankers/glacier2/presimulate.py --tag b75` on 4 workers of 4 threads into GLACIER's default cache,
counted and timed. frag2 (with its fold tables), glacier and analogue on these tables exist from branch `ranker-b75`.

## The dev read and the adoption rule

`rankers/scope.py compare --pair combined3_regroup_top300_b75_poolstruct_glacier2 300:b75
combined3_regroup_top300_poolstruct 300` (C on the b75 tables against P's export
`predict/rerank_model_combined3_regroup_top300_poolstruct.json`, md5 `e6096eb05176ecee6cea62aab70e0080`, on S1's
`_top300` tables), paired by molecule over the GLACIER-clean dev molecules (`build/rankers/regroup/dev_glacier_clean.txt`,
md5 `61f6f58958d7c6341cf75db6212c9f22`: tier 1 without the final slice `benchmark/frozen/final_slice_t1.txt`, md5
`17a8b76f9649527754297aaee448260f`, which is never read; no `--final`), with the tier-2 out-of-fold files of both runs
(`--oof`; P's `build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet`).

Readings, all reported either way: class 1 (refs >= 1), class 2 over would-be A and over would-be B (plain rows), the
regrouped would-be-B class 2 on the kept and on the resampled table, tier 2 out of fold, and the expected board delta
0.19 d(class 1, refs >= 1) + 0.28 d(class 2, would-be A) + p2B d(regrouped) at p2B 0, 0.1, 0.2 and 0.3, the regrouped term
the per-molecule mean of the kept and the resampled tables' differences, with the joint-bootstrap 95 % interval
(`rankers.realistic.board_reading`, 1,000 resamples, seed 0).

**C is adopted if all three hold** (compare's `rule_amended` block, `rankers/scope.py` `RULE2`):

1. the expected board delta against P at p2B = 0.2 is above zero and its 95 % interval lies above zero (lower bound > 0);
2. would-be-A class 2: d >= -0.03 against P;
3. class 1 (refs >= 1): d >= -0.03 against P.

Nothing else decides: tier 2 out of fold, would-be B on the plain rows, the other shares and the CASMI read below are
reported, not ruled on. For the record, the same compare also pairs C against S1 (`combined3_regroup_top300 300`) and
against the plain b75 recipe (`combined3_regroup_top300_b75 300:b75`, its export in `build/rankers/b75/models/`), with
their out-of-fold files, so that the three gains' additivity on the dev set is visible.

## The CASMI read (once, whatever the dev rule says; information, it decides nothing)

poolstruct and glacier2 scored on the b75 CASMI table (`rankers/score.py --scorer <s> --external casmi_b75`, glacier2 at
G 100, GLACIER's default cache), then one read through the reader:

```
rankers/casmidiag/read_casmi.py --external casmi_b75 --models combined3_regroup_top300_b75_poolstruct_glacier2 \
    --model combined3_regroup_top300_b75_poolstruct_glacier2=<the export> --name stack3_read --log "..."
```

over the 392 new molecules and the reader's groups, paired against S1's and P's recorded served reads, logged in
`results/benchmark/casmi2022/reads.log`. As information, the same per-molecule reciprocal ranks are paired against the
recorded table reads of the plain b75 recipe (`b75_read_combined3_regroup_top300_b75.rr.csv`, 0.3556) and of glacier2
(`glacier2_read_merge_rerank_combined3_regroup_top300_glacier2.rr.csv`), with no new read of either model. What the
user would want to see: C's difference against P on the new molecules with its interval, and how C's gain over S1
compares with the sum of the three single gains (+0.031, +0.0245, +0.0124).

## If adopted

Registered as `merge_rerank_combined3_regroup_top300_b75_poolstruct_glacier2`, its `submission` string beginning
"NOT A SUBMISSION CANDIDATE: do not submit" (submissions are the user's decision): P's variant (S1's settings, `top`
300, `keep` 350, `scorer_extra.glacier_top_positions` 100, the kaggle datasets `mass-spec-glacier` and
`mass-spec-analogue`) with the extra scorers `frag2 glacier glacier2 analogue poolstruct`, C's export moved into
`predict/`, a `ranker` block (`predict.ranker.variant_ranker`) naming the b75 checkpoint and tier-A embeddings in a new
dataset directory `build/rankers/stack3/kaggle_dataset/` (with a manifest; not uploaded), table tag `b75`, and that
dataset added to the kaggle block. Then the skew check end to end (`benchmark/baselines.py ... --tiers 1`, the variant
alone, then `rankers/skew.py`: 0 molecules differing) and the check that S1's and P's served lists are unchanged by this
branch's code. If the rule fails, nothing is registered and the numbers are recorded.
