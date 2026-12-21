# DN15 deterministic fragment and scaffold assembly

Three predeclared experiments on the full 2,146-molecule DEV panel, with 1,010 harder would-be-3 molecules. The exact and radius t=.7 conditions use the pinned round10 depth1000 post-filter references. All evidence is adaptive DEV; paired 95% intervals use 4,000 bootstrap replicates, seed 20261107, and are unadjusted for this 15-arm research round.

The frozen mass-feasible baseline is stronger than the pool-only v20 champion on these masks. Its all-DEV exact/radius MRR is 0.05079/0.03001. Every candidate baseline is retained, with up to 1,000 additional unique metric keys (up to 1,300 total); raw generation has separate fixed limits. See [decisions](DECISIONS.md), [input audit](inputs.json) and [summary](summary.json).

| Arm | New capped reach exact/radius | Hard new reach exact/radius | MRR delta exact/radius | Worst incremental cost |
|---|---:|---:|---:|---:|
| [single_cut](single_cut/coverage.json) | 156/126 | 34/27 | +0.010158/+0.006477 | -0.014405 |
| [brics_linker](brics_linker/coverage.json) | 45/32 | 3/0 | +0.004939/+0.002237 | -0.009277 |
| [scaffold_graft](scaffold_graft/coverage.json) | 8/6 | 0/0 | +0.001258/+0.000885 | -0.000696 |

A coverage gain is not a score gain. For arms with reach gains, ranking uses the frozen channel tree with undefined two-parent provenance features set to NaN, using its learned missing-value routes. This preregistered compatible ranking avoids invented edit counts/priors, but is an extrapolation from one-parent training. The published .02 threshold and slots 2/5/10 are unchanged. Cost estimates reuse 609 held-out crossfit2 predictions, never the in-sample v20 fit.

The historical final30 encoder has possible benchmark-alias negative exposure. Full-panel ranking is exposure-affected; each scores.json additionally reports the manager-pinned 2,125-ID conservative alias-clean subset with its own paired scores, costs and nn_lib distributions. This subset audits one exposure path only. Generation never uses the encoder.

The harder proxy includes combinatorial synthetic conjugates; it is not a representative natural-product test set. Would-be A/B and hard strata are reported separately. No new source, external weight, GPU job, production change, final-slice metric, CASMI read, or Kaggle submission was used.

Per-arm paired coverage, score and cost CSVs preserve all molecule deltas. Each coverage.json reports raw/capped reach, retained control answers, validity, query coverage, budget saturation, runtime and the full nn_lib distribution for every condition and stratum. Null arms skip scoring as declared; no score is inferred from absent new reach. The public-board resolution is 0.03; no board projection is made.
