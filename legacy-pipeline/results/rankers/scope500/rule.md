# The rule of the scope-500 read (written and committed before any table, score table or read exists)

Branch `rankers-scope500`, from `main` at c3324c9, 4 November 2026. The submitted recipe S1
(`merge_rerank_combined3_regroup_top300`: frag2 + GLACIER + analogue in S5's trees, trained on the GLACIER-clean tier-2
molecules with the regrouped lists at a weight share of 0.20, an 800-round cap, S4's first 300 keys re-ranked, GLACIER
on the same-formula groups among the first 100) and the structure-prior recipe on top of it
(`merge_rerank_combined3_regroup_top300_poolstruct`, `results/rankers/poolprior/README.md`) are rebuilt with the
re-ranker and its scorers reading S4's first **500** keys (keep 550, the fill below 550 window candidates), GLACIER's
scope G staying 100. The CASMI 2022 held-out read (`results/benchmark/casmi2022/reads.md`) found 47 % of the would-be-B
answers missing from S1's lists and the scope page measured the regrouped would-be-B coverage at 0.901 within 300 and
0.931 within 500 (`results/rankers/scope/measure.json`), so the scope is the recall lever this page measures.

## The candidates and their counterparts

| candidate | scorers | trained as | paired against |
|---|---|---|---|
| A `combined3_regroup_top500` | frag2 glacier analogue | S1's recipe at `--top 500` | S1, `combined3_regroup_top300` |
| B `combined3_regroup_top500_poolstruct` | frag2 glacier analogue poolstruct | the same with poolstruct | `combined3_regroup_top300_poolstruct` |

Everything but the scope is the counterpart's: `rankers/stack.py --keep-ids build/rankers/regroup/dev_glacier_clean.txt
--max-rounds 800 --threads 12 --retier-train resample --retier-weight-share 0.20`, rank:ndcg, 2:1, variant A, depth 4,
min_child_weight 10, frag2's per-fold loss tables for the tier-2 out-of-fold rows. Known differences recorded rather
than removed: the `_top500` tables are a fresh build (tier-B embeddings on this build's torch threads; the prefix check
against the `_top300` tables is recorded), and the table builds and scorers run on 8 processes under the memory rule.

## The dev read (the scope page's amended rule, `results/rankers/scope/README.md`, phase 2)

`rankers/scope.py compare --pair A 500 S1 300 --pair B 500 poolstruct 300`, each model on its own scope's tier-1 tables,
paired by molecule over the GLACIER-clean dev molecules (tier 1 without the final slice; the slice is never read), with
the realistic readings of `rankers/realistic.py`. **A candidate is adopted if, against its counterpart:**

1. its expected board delta at a tier-B share of 0.2, `0.19 d(class 1, refs >= 1) + 0.28 d(class 2, would-be A) +
   0.2 d(regrouped)`, is positive with its joint-bootstrap 95 % interval above zero, the regrouped term being the
   per-molecule mean of the differences on the kept and the resampled tier-1 regrouped tables; and
2. would-be-A class 2 >= -0.03 and class 1 (refs >= 1) >= -0.03.

Reported beside the rule, not part of it: the deltas at p2B 0, 0.1, 0.2 and 0.3 for the kept table, the resampled one
and their mean; the plain would-be-B line; tier 2 out of fold on the plain rows and on the regrouped lists; the coverage
of the regrouped would-be-B answers within the first 500 against 300; each candidate against S1 at 300 (A against S1 is
the rule's pair; B against S1 is information).

An adopted candidate is registered (`rankers/scope.py register --top 500 --glacier-top 100 --base <counterpart>`:
`top` 500, `keep` 550, the counterpart's scorers and kaggle block, `glacier_top_positions` 100) with its `submission`
string marked **NOT A SUBMISSION CANDIDATE**: submissions are the user's decision. An unadopted candidate's export
leaves `predict/` for `build/rankers/scope500/models/`.

## The CASMI 2022 read (one read per adopted candidate, `results/benchmark/casmi2022/rule.md`)

Each adopted candidate is served once on `build/rankers/casmi2022/queries.parquet` through `predict/run.py` exactly as
the poolprior read was (`results/benchmark/casmi2022/poolprior_rule.md`: the full cleaned library, the AB pool, the
kernel's `pool_counts.parquet`, torch and GLACIER on 4 threads, GLACIER's default cache, 8 processes under the memory
rule, a fragment cache seeded by hard links from the poolprior read's), scored per group (new, new would-be A, new
would-be B, the AnalytiCon and eMolecules splits, the in-table molecules served) and paired against S1's and
poolstruct's recorded served reads on the same molecules. The read is appended to `reads.log`; the records are
`scope500_rule.md` (this section, copied there before the run) and `scope500_reads.{json,md}`. The CASMI read decides
nothing on this page; it is reported next to the dev read, with its would-be-B line read against the recall question.

## The checks of a registered candidate

The skew check (`rankers/skew.py --method merge_rerank_<label>` after `benchmark/baselines.py --methods ... --pool
build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB_s5 --tiers 1`) must find 0 molecules differing, and
`rankers/scope.py check-unchanged` must find S1's and poolstruct's lists unchanged on the sample. Both are heavy jobs
under the memory rule; if one cannot fit, its trace is recorded and the candidate stays unregistered.

## The Kaggle projection

For 400 molecules at N 500 from the scope page's per-candidate laptop costs times 6 (frag2 0.239 ms, analogue 0.085 ms,
the fragment check 0.113 ms per candidate; GLACIER unchanged at G 100, 1.655 h) plus poolstruct's per-candidate cost
measured from its `_top500` score-table seconds; reported in the README. The kernel's limit is 9 h.

## The memory rule

One heavy job at a time on this laptop. Every job runs under `rankers/scope500/memory_watchdog.py` (5 s samples, the
tree killed above 36 GB of python resident set; `build/rankers/scope500/memory_<job>.log`), table builds and scorers at
most 8 processes, GLACIER on 4 threads with its default cache, XGBoost at S1's 12 threads for the stacked runs only.
Each job's peak is recorded in the README.

## Amendment (4 November 2026, the user's decision through the coordinator; written before any stacked run or tier-1 read)

Step 4 runs **one stacked run and one candidate: B**, `combined3_regroup_top500_poolstruct` (scorers frag2 glacier
analogue poolstruct), paired with `combined3_regroup_top300_poolstruct`, which is the recipe going forward. Candidate A,
S1's recipe at 500, is **not run** unless the poolstruct kernel on Kaggle fails, which the coordinator would say; until
then it is skipped. The score tables of all four scorers are built as planned, since the poolstruct recipe needs them all.
The rule's conditions, the CASMI read and the checks are unchanged and apply to B; "A against S1" lines above are void.
