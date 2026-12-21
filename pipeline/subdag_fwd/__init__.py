"""SubDAG-512: Analytically Exact (`0.0001 Da`) Hierarchical 3-Cut Fragmentation-DAG Forward MS/MS Simulator.

Wave 35A (`w35a-subdag-fwd-v5`): orthogonal 5th forward physics simulator (`P(X|Y)`) beside
`GLACIER v2`, `FIORA v2 (w25a)`, `FIORA-Graphormer v3 (w29a/w33a)`, and `RingExo-416 (w31a)`:
  - 4-Level (Depth 0..3) stereo-free pure-RDKit Fragmentation-DAG (`max_frags=512`, `max_dag_edges=1024`)
    with explicit directed `parent -> child` multi-step cascade edges and chemistry/Even-Electron-gated
    6-carrier x 5-H-shift exact-mass channels.
  - 6-Layer Condition-FiLM Directed Bond-Priority MPNN + Global Virtual Node (`d_model=352`) feeding
    a 3-Layer Hierarchical Fragmentation-DAG Message Passing Network (top-down energy flow + bottom-up
    depletion + depth-stratified global sibling competition) and Dual Forward Peak + Neutral-Loss heads.
  - 100% pure PyTorch & pure-RDKit, `weights_only=True`, `allow_pickle=False`, `P3 == 0.0` stereo-free,
    native FP32 on Tesla T4 (`sm_75`) & CPU, verified BF16 on Ampere/Ada (`sm_80+`).
  - Supports both single `subdag_v5` checkpoints and `subdag_v5_ensemble_v1` `50/50` bundles with `1x`
    shared stereo-free CPU featurization across ensemble members and multi-GPU shards.
"""
from __future__ import annotations

from pipeline.subdag_fwd.featurizer import (
    ADDUCTS,
    CE_KINDS,
    INSTRUMENTS,
    MAX_ATOMS,
    MAX_DAG_EDGES,
    MAX_FRAGS,
    N_CARRIERS,
    N_DAG_EDGE_KINDS,
    N_FRAG_DEPTHS,
    N_FRAG_KINDS,
    N_H_SHIFTS,
    N_SLOTS_PER_FRAG,
    POLARITIES,
    SubDAGGraph,
    adduct_id,
    ce_features,
    featurize_subdag,
    infer_adduct_from_precursor,
    instrument_id,
    polarity_id,
    strip_stereo,
)
from pipeline.subdag_fwd.infer import (
    DEFAULT_METRIC,
    DEFAULT_NULL_CE_POLICY,
    ENSEMBLE_FORMAT,
    ENSEMBLE_SCHEMA_VERSION,
    SINGLE_FORMAT,
    VALID_COMBINE_MODES,
    VALID_METRICS,
    VALID_NULL_CE_POLICIES,
    SubDAGBundleHandle,
    build_subdag_ensemble_bundle,
    featurize_smiles_map,
    load_subdag_bundle,
    run_bundle_p3_and_parity,
    score_candidate_queries,
    score_subdag_bundle_queries,
)
from pipeline.subdag_fwd.model import (
    TRACKED_MODULES,
    SubDAGConfig,
    SubDAGModel,
    batch_to_device,
    collate_subdag_graphs,
    compute_model_health,
    is_bf16_amp_supported,
    load_checkpoint,
    save_checkpoint,
)
from pipeline.subdag_fwd.prod_scorer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_SPECTRA,
    VALID_ROUTINGS,
    blend_subdag_into_scores,
    compute_active_mol_mask,
    load_query_spectra_by_mol,
    score_queries_subdag,
    score_shortlist_subdag,
)

__all__ = [
    "ADDUCTS",
    "CE_KINDS",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_SPECTRA",
    "DEFAULT_METRIC",
    "DEFAULT_NULL_CE_POLICY",
    "ENSEMBLE_FORMAT",
    "ENSEMBLE_SCHEMA_VERSION",
    "INSTRUMENTS",
    "MAX_ATOMS",
    "MAX_DAG_EDGES",
    "MAX_FRAGS",
    "N_CARRIERS",
    "N_DAG_EDGE_KINDS",
    "N_FRAG_DEPTHS",
    "N_FRAG_KINDS",
    "N_H_SHIFTS",
    "N_SLOTS_PER_FRAG",
    "POLARITIES",
    "SINGLE_FORMAT",
    "TRACKED_MODULES",
    "VALID_COMBINE_MODES",
    "VALID_METRICS",
    "VALID_NULL_CE_POLICIES",
    "VALID_ROUTINGS",
    "SubDAGBundleHandle",
    "SubDAGConfig",
    "SubDAGGraph",
    "SubDAGModel",
    "adduct_id",
    "batch_to_device",
    "blend_subdag_into_scores",
    "build_subdag_ensemble_bundle",
    "ce_features",
    "collate_subdag_graphs",
    "compute_active_mol_mask",
    "compute_model_health",
    "featurize_smiles_map",
    "featurize_subdag",
    "infer_adduct_from_precursor",
    "instrument_id",
    "is_bf16_amp_supported",
    "load_checkpoint",
    "load_query_spectra_by_mol",
    "load_subdag_bundle",
    "polarity_id",
    "run_bundle_p3_and_parity",
    "save_checkpoint",
    "score_candidate_queries",
    "score_queries_subdag",
    "score_shortlist_subdag",
    "score_subdag_bundle_queries",
    "strip_stereo",
]
