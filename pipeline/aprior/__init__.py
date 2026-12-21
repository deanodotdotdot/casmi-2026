"""APRIOR: Structure-only ESI Adduct-Ionization Prior `P(adduct_class | structure)`.

Self-contained runtime package (ZERO imports from `pipeline.results.*` or `legacy-pipeline`,
ZERO pickle / xgboost / lightgbm / torch runtime dependencies — safe to bundle directly in Kaggle `code.zip`).
"""
from __future__ import annotations

FORMAT_VERSION = "aprior_gbdt/v1"

# Seven canonical ESI ionization adduct classes
ADDUCT_CLASSES: tuple[str, ...] = (
    "pos_mh",
    "pos_na_k",
    "pos_nh4",
    "pos_h2o",
    "neg_mh",
    "neg_formate",
    "neg_cl",
)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ADDUCT_CLASSES)}

# Exact mapping from canonical normalized adducts (`clean.adducts.norm_adduct`) -> APRIOR class
ADDUCT_TO_CLASS: dict[str, str] = {
    "[M+H]+": "pos_mh",
    "[M+Na]+": "pos_na_k",
    "[M+K]+": "pos_na_k",
    "[M+NH4]+": "pos_nh4",
    "[M-H2O+H]+": "pos_h2o",
    "[M-2H2O+H]+": "pos_h2o",
    "[M-H]-": "neg_mh",
    "[M-H2O-H]-": "neg_mh",
    "[M+CH2O2-H]-": "neg_formate",
    "[M+Cl]-": "neg_cl",
}

__all__ = [
    "FORMAT_VERSION",
    "ADDUCT_CLASSES",
    "CLASS_TO_IDX",
    "ADDUCT_TO_CLASS",
]
