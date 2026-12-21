"""FIORA-timsTOF v2: Pure-PyTorch multi-cut bond-cleavage forward MS/MS physics simulator.

Predicts per-bond / per-fragment MS/MS peak probabilities across 1-bond acyclic
cleavages, 2-bond same-ring (retro-Diels-Alder / cross-ring / macrocycle) cuts,
2-bond acyclic cuts, 3-bond ring+acyclic & fused-ring multi-cuts, 28 small &
multi-step parent neutral losses, and precursor survival, conditioned on
instrument class, continuous stepped collision energy `(min, mean, max, stepped)`,
and all 10 competition adducts.
"""
from __future__ import annotations

from pipeline.fiora_timstof.chemistry import (
    ADDUCTS,
    CE_KINDS,
    INSTRUMENTS,
    MAX_ATOMS,
    MAX_FRAGS,
    N_CARRIERS,
    N_FRAG_TYPES,
    N_H_SHIFTS,
    N_LOSSES,
    N_SLOTS_PER_FRAG,
    adduct_id,
    ce_features,
    featurize_molecule,
    infer_adduct_from_precursor,
    instrument_id,
    strip_stereo,
)

__all__ = [
    "ADDUCTS",
    "CE_KINDS",
    "INSTRUMENTS",
    "MAX_ATOMS",
    "MAX_FRAGS",
    "N_CARRIERS",
    "N_FRAG_TYPES",
    "N_H_SHIFTS",
    "N_LOSSES",
    "N_SLOTS_PER_FRAG",
    "adduct_id",
    "ce_features",
    "featurize_molecule",
    "infer_adduct_from_precursor",
    "instrument_id",
    "strip_stereo",
]
