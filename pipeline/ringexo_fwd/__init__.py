"""RingExo-Fwd v4: Analytically exact (`0.0001 Da`) Ring+Exocyclic forward MS/MS physics simulator.

Wave 31A (`w31a-ringexo-fwd-v4`): genuinely orthogonal 4th forward simulator beside
`GLACIER v2`, `FIORA v2 (w25a)`, and `FIORA-Graphormer v3 (w29a)`:
  - `RingExo-416` stereo-free cleavage graph (`max_frags=416`, 1-bond/2-bond/RDA-ring/
    labile 1-exo+2-ring/2-exo+2-ring/3-acyc/fused-ring + 47 NP parent neutral losses)
  - Substructure-gated Even-Electron 8-carrier exact-mass physics (`40` masked slots/frag,
    zero `frag+HCOO-`/`frag+Cl-`/`frag+NH4+` bloat, `~783` unique masses/mol, `-45%` leaner than `w29a`)
  - Dual Atom-Bond Line-Graph GatedGCN + Explicit SSSR Ring-System Virtual Nodes
  - Mass-Ordered Cascade Cross-Fragment Transformer with zero-sync vectorized pairwise `Delta m/z`
    neutral-loss attention bias
  - Dual-Space Exact-Mass Generative Objective (`0.70` forward peak + `0.30` exact neutral-loss)
  - 100% pure PyTorch, `weights_only=True`, `allow_pickle=False`, `P3 == 0.0` stereo-free.
"""
from __future__ import annotations

from pipeline.ringexo_fwd.featurizer import (
    ADDUCTS,
    ADDUCT_CARRIER_OFFSETS,
    ADDUCT_CARRIER_ON_LOSS,
    ADDUCT_CARRIER_REQ,
    ADDUCT_POLARITY,
    ADDUCT_PREC_OFFSET,
    CE_KINDS,
    INSTRUMENTS,
    MAX_ATOMS,
    MAX_FRAGS,
    MAX_RINGS,
    MOTIF_BIT_2OH,
    MOTIF_BIT_ALL_SGL,
    MOTIF_BIT_CH2O,
    MOTIF_BIT_COO,
    MOTIF_BIT_KETENE,
    MOTIF_BIT_NH3,
    N_CARRIERS,
    N_H_SHIFTS,
    N_LOSSES,
    N_SLOTS_PER_FRAG,
    POLARITIES,
    RingExoGraph,
    adduct_id,
    ce_features,
    featurize_molecule,
    infer_adduct_from_precursor,
    instrument_id,
    polarity_id,
    resolve_effective_carrier_adduct,
    strip_stereo,
)

__all__ = [
    "ADDUCTS",
    "ADDUCT_CARRIER_OFFSETS",
    "ADDUCT_CARRIER_ON_LOSS",
    "ADDUCT_CARRIER_REQ",
    "ADDUCT_POLARITY",
    "ADDUCT_PREC_OFFSET",
    "CE_KINDS",
    "INSTRUMENTS",
    "MAX_ATOMS",
    "MAX_FRAGS",
    "MAX_RINGS",
    "MOTIF_BIT_2OH",
    "MOTIF_BIT_ALL_SGL",
    "MOTIF_BIT_CH2O",
    "MOTIF_BIT_COO",
    "MOTIF_BIT_KETENE",
    "MOTIF_BIT_NH3",
    "N_CARRIERS",
    "N_H_SHIFTS",
    "N_LOSSES",
    "N_SLOTS_PER_FRAG",
    "POLARITIES",
    "RingExoGraph",
    "adduct_id",
    "ce_features",
    "featurize_molecule",
    "infer_adduct_from_precursor",
    "instrument_id",
    "polarity_id",
    "resolve_effective_carrier_adduct",
    "strip_stereo",
]
