"""W13-C1: MIST-style Dual-Polarity Subformula + Pairwise Neutral-Loss Transformer.

Two-head architecture:
  - Head 1: 5,286-bit stereo-stripped fingerprint predictor
    (`[Morgan-4096 (r=2) | MACCS-166 | Morgan-1024 (r=3)]`, PG-03 locked spec).
  - Head 2: Subformula-Peak <-> 2D Heavy-Atom Graphormer Bidirectional MaxSim +
    Contrastive head (initialized from GLACIER `s3_arm3_v2.pt`, `strip_stereo=False`).

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from pipeline.subformula_ranker.fp_targets import (
    FP_TOTAL_BITS,
    MACCS_BITS,
    MORGAN_R2_BITS,
    MORGAN_R3_BITS,
    compute_fp_5286,
    compute_morgan_r3_1024,
    pack_bits_5286,
    unpack_bits_5286,
)
from pipeline.subformula_ranker.sim_augment import (
    RealSpectrumTemplate,
    RealTemplateBank,
    SHARED_SIM_ADDUCTS,
    SimAugmentConfig,
    augment_sim_batch_from_templates,
    augment_sim_with_real_template,
    extract_real_template,
)
from pipeline.subformula_ranker.tokenizer import (
    ADDUCT_LIST,
    ADDUCT_TO_ID,
    CAND_FEAT_DIM,
    N_ELEMENTS,
    SUBFORMULA_ELEMENT_ORDER,
    TokenizerConfig,
    apply_sim_subformula_dropout,
    tokenize_spectrum,
)

__all__ = [
    "ADDUCT_LIST",
    "ADDUCT_TO_ID",
    "CAND_FEAT_DIM",
    "FP_TOTAL_BITS",
    "MACCS_BITS",
    "MORGAN_R2_BITS",
    "MORGAN_R3_BITS",
    "N_ELEMENTS",
    "RealSpectrumTemplate",
    "RealTemplateBank",
    "SHARED_SIM_ADDUCTS",
    "SUBFORMULA_ELEMENT_ORDER",
    "SimAugmentConfig",
    "TokenizerConfig",
    "apply_sim_subformula_dropout",
    "augment_sim_batch_from_templates",
    "augment_sim_with_real_template",
    "compute_fp_5286",
    "compute_morgan_r3_1024",
    "extract_real_template",
    "pack_bits_5286",
    "tokenize_spectrum",
    "unpack_bits_5286",
]
