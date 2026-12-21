"""The fitted weights of the score (score.py), shipped with the code: written by pipeline/isomer_rank/fit.py, not by
hand. TIER is the tier the stage runs by default. A, LAMBDA and B are tier 0's (B = 0: no spectral term), with
PROVENANCE; TIER1 holds tier 1's a, lambda and b, the adduct weights and the checkpoint they were fitted with, with
PROVENANCE_TIER1 (None before tier 1's fit). pipeline/results/isomer_rank/fit.json and fit_tier1.json hold the fits in
full."""

TIER = 0  # the tier the stage runs by default (stage.py --tier)
A = 3.891  # formula_llr
LAMBDA = 0.0999  # pop = log1p(pmid_count) + log1p(patent_count)
B = 0.0  # the spectral term: none in tier 0
Q = 0.3333333333333333  # the class share the weights were fitted at (score.Q)
PROVENANCE = {'fitted_by': 'pipeline/isomer_rank/fit.py',
 'record': 'pipeline/results/isomer_rank/fit.json',
 'date': '2026-11-12',
 'git_commit': '0f972f2f22276c5ad7c6676f32b9ef96223b3efd-dirty',
 'sets': ['tier2', 'tier1_gnps_in_a_database'],
 'molecules': 3967,
 'by_tier': {'tier1': 902, 'tier2': 3065},
 'candidates': {'tier1': {'path': '/home/dean/mass-spec-lookup-confidence/build/formula_to_isomer/tier1/formula_to_isomer',
                          'git_commit': 'a05d33b3c16205ebdb97f559bbddc3d40b366c2c-dirty'},
                'tier2': {'path': '/home/dean/mass-spec-lookup-confidence/build/formula_to_isomer/tier2/formula_to_isomer',
                          'git_commit': 'a05d33b3c16205ebdb97f559bbddc3d40b366c2c-dirty'}},
 'weighted_to': 'coconut_no_library',
 'l2': 0.0001,
 'mean_log_probability_of_the_answer': -4.7256,
 'spread_between_folds': {'a': {'min': 3.7806, 'max': 4.0984, 'sd': 0.13},
                          'lambda': {'min': 0.0955, 'max': 0.1027, 'sd': 0.003}}}
TIER1 = {'a': 2.2023,
 'lambda': 0.015,
 'b': 25.8814,
 'q': 0.3333333333333333,
 'adduct_weights': 'legacy',
 'adduct_weights_table': None,
 'ranker_sha256': '75377ed06b3f586e456d8b88eb7f73bfe921fc44803711e954b89a5cdc3f44a9',
 'ranker_file': 'sim50.pt'}
PROVENANCE_TIER1 = {'fitted_by': 'pipeline/isomer_rank/fit.py --tier 1 --cache-name sim50',
 'record': 'pipeline/results/isomer_rank/fit_tier1_sim50.json',
 'date': '2026-11-12',
 'git_commit': 'c7fececd1433b298b87e4723e61fe4f666358853-dirty',
 'sets': ['tier2', 'tier1_gnps_in_a_database'],
 'molecules': 3967,
 'by_tier': {'tier1': 902, 'tier2': 3065},
 'weighted_to': 'coconut_no_library',
 'l2': 0.0001,
 'adduct_weights': "the archive's (contrastive.ADDUCT_WEIGHTS)",
 'checkpoint': 'build/isomer_rank/ranker/sim50.pt',
 'mean_log_probability_of_the_answer': -2.0472,
 'spread_between_folds': {'a': {'min': 1.8275, 'max': 2.4797, 'sd': 0.2569},
                          'lambda': {'min': 0.0126, 'max': 0.0183, 'sd': 0.0023},
                          'b': {'min': 25.6956, 'max': 26.3534, 'sd': 0.2768}}}
