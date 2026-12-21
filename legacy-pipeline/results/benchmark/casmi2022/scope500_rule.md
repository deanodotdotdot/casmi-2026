# The rule of the CASMI 2022 read of the scope-500 candidates (written and committed before any run)

Branch `rankers-scope500` (from `main` at c3324c9), 4 November 2026, the CASMI section of
`results/rankers/scope500/rule.md` copied here before the run, as `poolprior_rule.md` was for the poolprior read. The
held-out set is `README.md`'s: 392 molecules outside the cleaned table (202 would-be A, 182 would-be B, 8 would-be 3),
and the read is the **served** condition of `rule.md` through `predict/run.py`. This page chooses nothing: no final,
no submission; the CASMI read is reported next to the dev read of `results/rankers/scope500/rule.md`.

## The models, one read each

| model | variant | read |
|---|---|---|
| S1, the control | `merge_rerank_combined3_regroup_top300` | its recorded served read (commit 2a45838, `merge_rerank_combined3_regroup_top300_served.per_molecule.csv`), re-scored and checked equal, not re-run |
| S, the second control | `merge_rerank_combined3_regroup_top300_poolstruct` | its recorded served read (commit 0f75460, `merge_rerank_combined3_regroup_top300_poolstruct_served.per_molecule.csv`), re-scored and checked equal, not re-run |
| A | `merge_rerank_combined3_regroup_top500` | one serving run, only if adopted by the dev rule and registered |
| B | `merge_rerank_combined3_regroup_top500_poolstruct` | one serving run, only if adopted by the dev rule and registered |

A candidate the dev rule does not adopt is not read here.

## The condition and the command

Exactly the poolprior read's (`poolprior_rule.md`): `build/rankers/casmi2022/queries.parquet` (1,092 raw spectra of
496 molecules, cleaned by the serving path), the full cleaned library, the AB pool, the kernel's `pool_counts.parquet`,
the shipped checkpoint and tier-A embeddings, torch and GLACIER on 4 threads, GLACIER's default cache (`GLACIER_SIM_CACHE`
unset; the CASMI molecules' simulations within the first 100 keys are cached by the earlier reads, and any new one is
appended to the default cache), **8 processes** (the memory rule of `results/rankers/scope500/rule.md`; the process
count moves no value), a fragment cache seeded by hard links from the poolprior read's
(`build/rankers/scope500/casmi/fragments`), each run under the memory watchdog.

```
.venv/bin/python -I predict/run.py --method <variant> --spectra build/rankers/casmi2022/queries.parquet --library build/clean/combined.parquet \
    --pool build/pool/pool.parquet --processes 8 --threads 4 --pool-counts build/kaggle/code_dataset/pool_counts.parquet \
    --fragment-cache build/rankers/scope500/casmi/fragments --out build/rankers/scope500/casmi/submissions/<variant>_served.csv \
    --timing-json build/rankers/scope500/casmi/submissions/<variant>_served.json
```

## What is reported (`rankers/scope500/casmi_reads.py`; `scope500_reads.json` and `.md`)

The competition's scorer on each submission against `build/rankers/casmi2022/answers.parquet`, the groups of
`benchmark/casmi2022.py`, with **new**, **new, would-be A** and **new, would-be B** first: MRR@25 with its 95 %
bootstrap interval, hit@1, hit@25 and the formula of the top guess; the paired difference of each candidate against
S1 and against S over the same molecules (the difference, its 95 % interval, the share of resamples above zero); and,
for the recall question, hit@25 on new would-be B against S1's (the share of these molecules whose answer is in the
list at all). The per-molecule tables go to `<variant>_served.per_molecule.csv`; the read is appended to `reads.log`.

## Amendment (4 November 2026, before any run)

Per the amendment of `results/rankers/scope500/rule.md`: only candidate B (`merge_rerank_combined3_regroup_top500_poolstruct`)
is built and, if adopted, read here; A is not run unless the coordinator says the poolstruct kernel failed on Kaggle.
