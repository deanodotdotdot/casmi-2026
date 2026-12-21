"""F7-AnaCross (Stage 1B): neural Struct->Spec cross-spectrum comparator over measured structural relatives.

Each candidate c of a same-formula slate is represented by its M = 8 closest strictly non-self measured relatives r in
the reference library (stereo-free Morgan r2 Tanimoto >= 0.35, |dM| <= 200 Da). The query spectrum q is compared with
each relative's measured spectrum by physics-guided peak-to-peak cross attention (direct and dM-shifted fragment
kernels) plus an exact analytical physics vector; the relative set is pooled per candidate and a comparative slate
transformer scores the candidates. The comparative score is the blind twin difference z = real - blind (the same
network with every query peak removed), zero-meaned per slate, and exactly 0 when the query has no peaks.

Modules:
  common        vocabularies (no instrument token), peak preparation, stereo-free chemistry, the stereo-free
                structural-edit features of a (candidate, relative) pair
  retrieval     instrumented reads, the reference structure table, the numba top-M structural search with an
                exclusion mask, and the reference spectra (usable rows, representative spectrum per key and polarity)
  pack_builder  the leak-free training pack: the pack_diffcross_v2 molecules, slates, pairs and query spectra plus the
                relatives of every pack molecule (ban- and validation-filtered pool) and their compact spectra
  physics       the pairwise mass-physics kernels and the analytical physics vector (torch, float32)
  slates        evaluation slates (low-diameter expander design) and the exact least-squares potential
  model         AnaCross: shared peak-token encoder, CrossSpecBlock, relative-set aggregator, slate transformer
  train         trainer: slate CE + pair CE + twin swap + donor-null calibration + blind penalty, exact resume
  contexts      candidate contexts (relatives, expander slates, units, jobs, stores) and their LS potentials, shared
                by the evaluation and production scorers
  score_s_sel   S_sel / S_conf scorer and its controls (strict hide_noref and strict cross-set exclusion), scorecard;
                multi-checkpoint ensembles with the 1.25x spread-ratio calibration (scoring.ensemble_z)
  eval_colab_s_sel  two-stage scorer: local bundle, GPU forward pass on Colab (one or more checkpoints), local
                reconstruction
  build_ref_meta  the compact per-spectrum reference metadata (ref_meta.npz) for production
  prod_scorer   offline production scoring inside the isomer stage (fusion.finalize_and_write_mode; default OFF)
  colab_launch  Colab training launcher (H100 -> A100 -> L4, retries, budget guards, dry run)

No rank-cutoff statistic is computed anywhere in this package.
"""

PACKAGE_VERSION = "orth_anacross/v1"
