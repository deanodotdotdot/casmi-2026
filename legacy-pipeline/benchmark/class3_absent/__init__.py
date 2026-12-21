"""A naturally-absent class-3 cohort drawn from the cleaned library (results/evaluation/class3-absent/README.md).

Library molecules whose only pool row is their own library-only row (no PubChem CID, not in COCONUT) are class 3 by the
host's definition. After removing the GNPS multiplex synthesis products and the enveda-180 (Enamine) screening compounds,
the natural-product-like remainder is frozen as a measured, genuinely absent cohort and read with the class-3 channel.

Modules:
  common      paths, constants, small shared helpers (the pure functions the tests cover)
  multiplex   the multiplex MGFs (data/gnps_multiplex, untrusted) parsed with clean.readers and keyed
  census      experiment 1, steps 1 to 3: the universe, the absence evidence, the per-molecule classification
  pubchem     experiment 1, step 2: the live PUG REST spot-check of a seeded sample
  cohort      experiment 1, steps 4 and 5: the pre-registered rule, the scaffold-blocked split, the query spectra, the freeze
  novelty     experiment 1, step 6: the shared novelty diagnostics and the oracle reach with perfect retrieval
  read        experiment 2: the class-3 channel read on the cohort's dev part and on a matched multiplex sample

Inputs are read from MASS_SPEC_INPUT_ROOT (the primary checkout); outputs go to this worktree's build/class3_absent/
(private) and results/evaluation/class3-absent/.
"""
