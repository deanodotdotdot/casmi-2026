# Records of the experiments on branches that were never merged

On 1 December 2026, 38 local branches were not merged into `main`, and 36 of them were not on `origin`. Their experiments' summaries, result files and scripts existed on those branches only. This page lists them. Every file that a branch added under `pipeline/results/` was copied to `main`'s tree that day, unchanged, so that it can be read, cited and searched without a branch. The code that a branch changed outside `pipeline/results/` was not copied: it stays on the branch. All 36 branches were pushed to `origin` later that day, so each branch's code now has a second copy; the column "On `origin`" shows the state before that push.

Read a record as its date says: it describes the pipeline of that day, and many name a set of weights that is no longer the default. A summary may link to a file that only its branch holds.

| Branch | Last commit | On `origin` | What it read (the summaries it added) | Other files copied |
|---|---|---|---|---:|
| `design/enumerate-and-score` | 2026-11-17 `07e160a2` | yes | [Enumerate and score: Steps 0, 1 and 2](isomer_search/README.md)<br>[Enumerate and score: the pilot (Step 2), read once](isomer_search/pilot.md)<br>[Enumerate and score on Kaggle: the notebook, its dry runs and the forecast](isomer_search/submission.md) | 11 |
| `exp-consensus-term` | 2026-11-17 `da43efdf` | no | [A structural-consensus term: read, not adopted (17 November 2026)](isomer_rank/consensus_term.md) | 2 |
| `exp-fiora-term` | 2026-11-17 `3bd4900a` | no | [FIORA's simulated spectra beside GLACIER's (17 November 2026)](fiora/fiora_term.md) | 3 |
| `exp-fragment-term` | 2026-11-17 `fa489641` | no | [Fragment-term variants inside the formula: read, none adopted (17 November 2026)](isomer_rank/fragment_variants.md) | 4 |
| `exp-glacier-energy` | 2026-11-17 `85ba1388` | no | [GLACIER's term at the query's collision energy (17 November 2026)](simulated_feature/energy.md) | 2 |
| `exp-hubness` | 2026-11-17 `678f5f84` | no | [A hub correction of the ranker's cosine: read, not adopted (17 November 2026)](isomer_rank/hub_correction.md) | 2 |
| `exp-joint-fit` | 2026-11-17 `2e31bef3` | no | [Every weight of the default set fitted together, on natural products (17 November 2026)](isomer_rank/joint_fit.md) | 7 |
| `exp-learned-np-prior` | 2026-11-17 `9972c513` | no | [A learned natural-product prior for the PubChem-only class (17 November 2026)](isomer_rank/learned_np_prior.md) | 3 |
| `exp-library-term` | 2026-11-17 `31bc52ef` | no | [The library rule with a score gate (17 November 2026)](isomer_rank/library_term.md) | 12 |
| `exp-mist-term` | 2026-11-17 `fdf4c516` | no | [MIST's predicted fingerprint as a ranking term (17 November 2026)](isomer_rank/mist_term.md) | 7 |
| `exp-query-denoise` | 2026-11-17 `f9d3568a` | no | [Cleaner query spectra for the spectral terms: read, not adopted (17 November 2026)](isomer_rank/query_denoise.md) | 2 |
| `exp-query-denoise-stage` | 2026-11-17 `a1e34de2` | no | [Cleaner query spectra for the spectral terms: read, not adopted (17 November 2026)](isomer_rank/query_denoise.md) (the copy is from `exp-query-denoise`) | 2 |
| `exp-ranker-ensemble` | 2026-11-17 `3ab0ac37` | no | (no summary page) | 0 |
| `exp-ranker-tta` | 2026-11-17 `19b2ab9b` | no | [Test-time augmentation of the query for the ranker's cosine: read, not adopted (17 November 2026)](isomer_rank/ranker_tta.md) | 2 |
| `exp-shortlist-depth` | 2026-11-17 `865bd16c` | no | [A deeper or better shortlist (17 November 2026)](isomer_rank/shortlist_depth.md) | 5 |
| `exp-sim-embedding` | 2026-11-17 `52ea1eff` | no | [The ranker's spectrum tower on GLACIER's simulated spectra: read, not adopted (17 November 2026)](simulated_feature/sim_embedding.md) | 3 |
| `exp-simulated-analogues` | 2026-11-17 `e8e2b0c9` | no | [Relatives of the query among GLACIER's simulated spectra (17 November 2026)](isomer_rank/simulated_analogues.md) | 2 |
| `exp-spectrum-pooling` | 2026-11-17 `e114ac24` | no | [How a molecule's spectra are pooled into the ranker's and GLACIER's cosines: read, not adopted (17 November 2026)](isomer_rank/spectrum_pooling.md) | 2 |
| `submit-combined` | 2026-11-17 `e4e8f06a` | no | (no summary page) | 3 |
| `exp-adduct-propensity` | 2026-11-18 `609b8b14` | no | [Which adducts a molecule formed, as evidence about its structure (18 November 2026)](isomer_rank/adduct_propensity.md) | 5 |
| `exp-annotated-refit` | 2026-11-18 `26276ffc` | no | [The vendor set's weights refitted on the development folds (18 November 2026)](isomer_rank/annotated_refit.md) | 10 |
| `exp-batch-assignment` | 2026-11-18 `962e52f4` | no | [Each structure is the answer of at most one molecule of a run (18 November 2026)](isomer_rank/batch_assignment.md) | 3 |
| `exp-class-weights` | 2026-11-18 `6e0ea2ca` | no | [The vendor set's weights refitted on the development folds (18 November 2026)](isomer_rank/annotated_refit.md) (the copy is from `exp-annotated-refit`)<br>[Spectral weights that differ by the candidate's class (18 November 2026)](isomer_rank/class_weights.md) | 17 |
| `exp-combined-2` | 2026-11-18 `6571aa7f` | no | [The pipeline on the evaluation datasets](evaluation/readings/exp-combined-2/pipeline_readings.md)<br>[The vendor set's weights refitted on the development folds (18 November 2026)](isomer_rank/annotated_refit.md) (the copy is from `exp-annotated-refit`)<br>[Spectral weights that differ by the candidate's class (18 November 2026)](isomer_rank/class_weights.md) (the copy is from `exp-class-weights`)<br>[The candidate sets of 17 and 18 November 2026 on one branch (`exp-combined-2`, 18 November 2026)](isomer_rank/combined_2.md)<br>[Proposed wording for the integrator's files (branch `exp-combined-2`, 18 November 2026)](isomer_rank/combined_2_proposals.md)<br>[True library hits that the library rule misses (18 November 2026, branch `exp-library-recall`)](isomer_rank/library_recall.md) | 48 |
| `exp-library-recall` | 2026-11-18 `e6219ea0` | no | [True library hits that the library rule misses (18 November 2026, branch `exp-library-recall`)](isomer_rank/library_recall.md) (the copy is from `exp-combined-2`) | 7 |
| `exp-ranker-adapter` | 2026-11-18 `be408d30` | no | (no summary page) | 8 |
| `exp-rare-view` | 2026-11-18 `3f5d9ba9` | no | [A pseudo-rare development view: does it predict the external check? (18 November 2026)](isomer_rank/rare_view.md) | 15 |
| `exp-refit-steps` | 2026-11-18 `0b8ec73e` | no | [The vendor set's weights refitted on the development folds (18 November 2026)](isomer_rank/annotated_refit.md) (the copy is from `exp-annotated-refit`)<br>[Further steps of the refit, after step C: read, none taken (18 November 2026)](isomer_rank/refit_steps.md) | 11 |
| `exp-source-prior` | 2026-11-18 `3027751e` | no | [Which annotated candidates look like a bought standard: COCONUT's sources as a graded prior (18 November 2026)](isomer_rank/source_prior.md) | 10 |
| `submit-sibling` | 2026-11-18 `e9232d89` | no | (no summary page) | 5 |
| `exp-small-peaks` | 2026-11-19 `1abfef32` | no | [The small peaks that the cleaning drops, as evidence of the isomer ranking: read, not adopted (19 November 2026)](isomer_rank/small_peaks.md) | 2 |
| `exp-small-peaks-learned` | 2026-11-19 `ee9afe64` | no | [Do the small peaks that the cleaning drops hold structure information? (19 November 2026)](isomer_rank/small_peaks_learned.md) | 3 |
| `study-cases` | 2026-11-19 `22ad1c31` | no | [The failure study: single cases read one by one](failure_study/cases.md) | 8 |
| `study-models` | 2026-11-19 `07ddc3c0` | no | [The failure study, part `models`: why do the two spectral models prefer a wrong isomer? (19 November 2026)](failure_study/models.md)<br>[Tables of the part `models` (generated by scripts/analyse_models.py)](failure_study/models_tables.md) | 8 |
| `study-spectrum` | 2026-11-19 `d4a98556` | no | [The failure study, part `spectrum`: what the query spectra hold (19 November 2026)](failure_study/spectrum.md) | 6 |
| `exp-glacier-finetune` | 2026-11-21 `f25c3b6a` | yes | [Fine-tuning GLACIER's intensity stage on measured spectra (21 November 2026)](glacier_finetune/README.md)<br>[Glycoside isomer ranking: methods not tried yet (a literature and web search, 21 November 2026)](glacier_finetune/glycoside_literature_search.md) | 37 |
| `exp-neighbour-default` | 2026-11-21 `58cbb474` | no | [The batch-analogue (neighbour) term on the vendor set: a board check (21 November 2026)](isomer_rank/neighbour_default.md) | 4 |
| `exp-virtual-nps` | 2026-11-27 `de036528` | no | (no summary page) | 10 |

## Files that two branches hold in different versions

The copy is the version of the branch with the later last commit. The other version stays on its branch.

| File | Copied from | Another version on |
|---|---|---|
| `pipeline/results/isomer_rank/combined_submission.json` | `exp-combined-2` | `submit-combined` |
| `pipeline/results/isomer_rank/query_denoise.json` | `exp-query-denoise` | `exp-query-denoise-stage` |
| `pipeline/results/isomer_rank/query_denoise.md` | `exp-query-denoise` | `exp-query-denoise-stage` |
| `pipeline/results/isomer_rank/scripts/query_denoise.py` | `exp-query-denoise` | `exp-query-denoise-stage` |
