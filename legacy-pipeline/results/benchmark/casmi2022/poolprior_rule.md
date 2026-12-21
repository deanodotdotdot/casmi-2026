# The rule of the CASMI 2022 read of the poolprior candidates (written and committed before any run)

Branch `integrate-poolprior-casmi` (from `rankers-poolprior` at 6d32e99, with `data-casmi2022` at 2a45838 merged),
3 November 2026, the coordinator's follow-up to `results/rankers/poolprior/README.md`: that page's three candidates were
read on the dev set, whose answers are natural-product-like by construction, and its evidence candidates lost on the
documented sets for a reason of the training tier's construction (tier 2 is COCONUT). The CASMI 2022 held-out set
(`README.md`, `rule.md`, `molecules.csv`) is the honest read the page said the benchmark lacks: 392 molecules outside the
cleaned table, 391 of them outside MassSpecGym, not selected by database membership (202 would-be A, 182 would-be B, 8
would-be 3). This page fixes the read before it is made. It chooses nothing: no final, no registration, no submission.

## The models, one read each

| model | variant | its export | its dev reading against S1 (`results/rankers/poolprior/compare_s1.md`) |
|---|---|---|---|
| S1, the control | `merge_rerank_combined3_regroup_top300` | `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`) | the reference; **its served read already exists** (commit 2a45838: `merge_rerank_combined3_regroup_top300_served.per_molecule.csv`, `reads.json`) and is **not re-run**: this branch's one change on the serving path, the tier passed to the scorers, leaves S1's lists unchanged (tier 1, 2,634 of 2,634 molecules under six conditions, `results/rankers/poolprior/unchanged_s1.json`), and a second read of S1 on this set would be a re-read the CASMI rule forbids |
| S, the structure priors | `merge_rerank_combined3_regroup_top300_poolstruct` (registered, not a submission candidate) | `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`) | board +0.0089 [+0.0035, +0.0146] at p2B 0.2; would-be A +0.0097; class 1 -0.0046; regrouped +0.0285 kept, +0.0417 resampled |
| E, the pool evidence | `merge_rerank_combined3_regroup_top300_poolevid` (temporary, below) | `build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolevid.json` (md5 `68b55daea260e4e6deb65fb9c49d62a1`) | -0.0548; would-be A -0.1351; class 1 -0.1357; regrouped +0.0298 / +0.0589 |
| B, both groups | `merge_rerank_combined3_regroup_top300_poolprior` (temporary, below) | `build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolprior.json` (md5 `d444703498f3677062656a3a2f3c0b69`) | -0.0411; would-be A -0.1008; class 1 -0.1172; regrouped +0.0361 / +0.0573 |

**The temporary variants.** E and B are registered for this read only, in the integration worktree's
`predict/merge_params.json`, as copies of S1's variant with the scorer appended, the model named by its absolute path
under `build/rankers/poolprior/models/` (never moved into `predict/`), the dataset `mass-spec-poolprior` in the kaggle
block (the scorer reads the tier-A table) and a `submission` string that begins "NOT A SUBMISSION CANDIDATE: do not
submit (temporary, the CASMI read only)". The edit is reverted after the runs (`git checkout predict/merge_params.json`)
and is never committed; the variant blocks as run are kept in the run records (`poolprior_reads.json`, `variants`).

## The condition and the command

The **served** condition of `rule.md`, through `predict/run.py` exactly as `results/benchmark/casmi2022/runs/chain.sh`
ran it: the CASMI query set `build/rankers/casmi2022/queries.parquet` (1,092 spectra of 496 molecules, raw rows the
serving path cleans), the full cleaned library, the AB pool, the kernel's `pool_counts.parquet`, the shipped checkpoint
and tier-A embeddings, torch on 4 threads, GLACIER on 4 threads with its default cache (`GLACIER_SIM_CACHE` unset; the
CASMI molecules' 19,879 simulations were made by S1's run and are cached, so the three runs should simulate nothing new;
any new simulation is appended to the default cache, as S1's were), 12 processes (the coordinator's budget; the process
count moves no value), and this branch's own fragment cache seeded from the CASMI run's by hard links
(`build/rankers/poolprior/casmi/fragments`). The submissions and timing records go to
`build/rankers/poolprior/casmi/submissions/<variant>_served.{csv,json}`.

```
.venv/bin/python -I predict/run.py --method <variant> --spectra build/rankers/casmi2022/queries.parquet --library build/clean/combined.parquet \
    --pool build/pool/pool.parquet --processes 12 --threads 4 --pool-counts build/kaggle/code_dataset/pool_counts.parquet \
    --fragment-cache build/rankers/poolprior/casmi/fragments --out build/rankers/poolprior/casmi/submissions/<variant>_served.csv \
    --timing-json build/rankers/poolprior/casmi/submissions/<variant>_served.json
```

## What is reported (`rankers/poolprior/casmi_reads.py`; `poolprior_reads.json` and `.md`)

The competition's scorer (`benchmark/scorer.py`) on each submission against `build/rankers/casmi2022/answers.parquet`,
the groups of `benchmark/casmi2022.py` (`groups_of`), with the three of the coordinator's question first: **new** (the
392 molecules outside the cleaned table), **new, would-be A** (202), **new, would-be B** (182). Per model and group:
MRR@25 with its 95 % bootstrap interval, hit@1, hit@25 and the formula of the top guess; and the paired difference
against S1 over the same molecules (`benchmark.scorer.paired_difference`: the difference, its 95 % interval, the share
of resamples above zero). S1's per-molecule reciprocal ranks are those of its recorded read; the script re-scores S1's
recorded submission with the same scorer and checks the result equals the recorded per-molecule file before pairing.
The per-molecule tables of the three new reads go to `results/benchmark/casmi2022/<variant>_served.per_molecule.csv`.

## How the structure prior's CASMI reading is named

The dev reading S is compared with is its regrouped gain, the mean of the kept and resampled tables, **+0.035** (the
would-be-B analogue), and its would-be-A gain, **+0.010**. On CASMI, for the paired difference S minus S1 on **new,
would-be B** (and, read the same way, on new would-be A against +0.010):

- **vanishes** if the 95 % interval includes zero;
- **matches** if the interval excludes zero and contains the dev value;
- **exceeds** if the interval's lower bound is above the dev value;
- **falls short** if the interval excludes zero and its upper bound is below the dev value.

E and B are reported the same way against their dev readings (regrouped +0.044 and +0.047, the means; would-be A -0.135
and -0.101), information only: the dev page already rejected them, and this read does not reopen that.

## What the read may not do

Tune anything, re-run a model with a changed setting, choose a final or a submission candidate, or register anything
permanently. One run per model; the read is logged in `reads.log` beside the CASMI branch's own.
