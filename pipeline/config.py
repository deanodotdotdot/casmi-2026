"""Single source of truth for declarative pipeline configuration, validation, and `--profile` / `--set` wiring.
Stdlib + `pipeline.paths` only: safe for `kaggle_upload.py`, offline Kaggle `code.zip`, and formula-only runs."""
from __future__ import annotations
import argparse, json, math, operator
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any
from pipeline.paths import INPUTS, OUT, ROOT

PROFILES_DIR, PROFILE_SCHEMA_VERSION = ROOT / "pipeline" / "profiles", "pipeline_profile/v1"
CATEGORIES: tuple[str, ...] = ("formula", "isomer", "ranker", "glacier", "flare", "iceberg", "combiner", "library", "shortlist")
FORMULA_RANK_MODES, RANKER_COMBINE_MODES = ("legacy", "window5_prior_ppm"), ("mean", "zscore_mean", "calibrated_mean")
ADDUCT_WEIGHT_PRESETS, POOLING_MODES = ("legacy", "formate_equal", "multi_adduct"), ("weighted-mean", "capped")
CENTRING_MODES, SHORTLIST_STRATEGIES = ("probability", "equal"), ("top", "stratified")
GLACIER_POS_INSTRUMENTS, GLACIER_POS_MODES = ("timsTOF", "Orbitrap", "QTOF"), ("mh", "adduct_energy")
GLACIER_NEG_INSTRUMENTS, GLACIER_NEG_MODES = ("timsTOF", "Orbitrap", "QTOF", "auto"), ("mh35", "adduct_energy")
GLACIER_NULL_ENERGIES, GLACIER_NEG_NULL_ENERGIES = ("35ev", "merge204060"), ("35ev", "merge204060", "inherit", "match")
GLACIER_MERGE_MODES, GLACIER_METRICS = ("bpi", "equal"), ("cosine", "entropy", "hybrid")
GLACIER_METRIC_SCOPES: tuple[str, ...] = ("all", "pos_only")
GLACIER_ION_LOSS_MODES: tuple[str, ...] = ("legacy", "keep_formate_mh", "precursor_only")
LIBRARY_MODES, LIBRARY_METRICS = ("legacy", "fragment_max", "continuous"), ("entropy", "cosine", "hybrid")
LIBRARY_PROMOTION_GUARDS: tuple[str, ...] = ("none", "a4b_dem_b2_s25_t95")
E180_LIBRARY_POLICIES: tuple[str, ...] = ("off", "exclude", "high_gate")
FLARE_MODES: tuple[str, ...] = ("combined", "maxsim")
INSTRUMENT_OVERRIDES: tuple[str, ...] = ("unknown", "timsTOF", "Orbitrap", "QTOF", "timsTOF->QTOF", "timsTOF->unknown")
FLARE_INSTRUMENTS: tuple[str, ...] = INSTRUMENT_OVERRIDES
ICEBERG_MODES: tuple[str, ...] = ("ensemble", "backfill", "replace")
ICEBERG_INSTRUMENTS: tuple[str, ...] = ("timsTOF", "Orbitrap", "QTOF", "auto")
ICEBERG_METRICS: tuple[str, ...] = ("hybrid", "cosine", "entropy")
ICEBERG_NULL_ENERGIES: tuple[str, ...] = ("35ev", "merge204060")
DEEP_REACH_STAGE1_MODES: tuple[str, ...] = ("ens4", "flare_v2")
W13C1_COND_WEIGHT_MODES: tuple[str, ...] = ("uniform", "mol_top1_pubchem", "mol_top3_pubchem_frac")
_UNSET = object()
_PROFILE_META_KEYS = frozenset({"schema_version", "name", "description", "status", "notes", "options"})
_SYMBOLIC_ROOTS = {"$INPUTS": INPUTS, "$ROOT": ROOT, "$OUT": OUT}

@dataclass(frozen=True)
class OptionSpec:
    """Declarative specification for one pipeline option."""
    key: str; category: str; default: Any; kind: str
    notebook_const: str | None = None; stack_key: str | None = None; notebook_default: Any = _UNSET
    kaggle_flag: str | None = None; choices: tuple[Any, ...] | None = None
    min_val: float | int | None = None; max_val: float | int | None = None; min_strict: bool = False
    kaggle_min_val: float | int | None = None; kaggle_filename: bool = False; notebook_copy_tag: str | None = None
    stage_only: bool = False; stage_target: str = "isomer_rank"; help: str = ""
    @property
    def eff_stack_key(self) -> str: return self.key if self.stack_key is None else self.stack_key
    @property
    def eff_notebook_default(self) -> Any: return self.default if self.notebook_default is _UNSET else self.notebook_default
    @property
    def eff_kaggle_flag(self) -> str: return self.kaggle_flag if self.kaggle_flag is not None else "--" + self.eff_stack_key.replace("_", "-")


# Ordered registry: every option across formula, isomer, ranker, glacier, flare, iceberg, combiner, library, shortlist.
# Order of entries with `notebook_const` matches `kaggle_upload.STACK_SPECS`.
OPTION_SPECS: tuple[OptionSpec, ...] = (
    # --- ranker ---
    OptionSpec("weights", "ranker", None, "str", help="weight set name, '+'-joined names, or dev weights parquet"),
    OptionSpec("adduct_weights", "ranker", None, "choice", choices=ADDUCT_WEIGHT_PRESETS, stage_only=True),
    OptionSpec("pooling", "ranker", None, "choice", choices=POOLING_MODES, stage_only=True),
    OptionSpec("centring", "ranker", None, "choice", choices=CENTRING_MODES, stage_only=True),
    # --- glacier ---
    OptionSpec("glacier_pos_checkpoint", "glacier", None, "path", notebook_const="GLACIER_POS", stack_key="glacier_pos", kaggle_filename=True, notebook_copy_tag="glacier_pos"),
    OptionSpec("glacier_pos_simulations", "glacier", None, "path_list"),
    OptionSpec("glacier_pos_instrument", "glacier", "timsTOF", "choice", choices=GLACIER_POS_INSTRUMENTS, notebook_const="GLACIER_POS_INSTRUMENT"),
    OptionSpec("glacier_pos_cache", "glacier", None, "path"),
    OptionSpec("glacier_pos_mode", "glacier", "mh", "choice", choices=GLACIER_POS_MODES, notebook_const="GLACIER_POS_MODE"),
    OptionSpec("glacier_neg_checkpoint", "glacier", None, "path", notebook_const="GLACIER_NEG", stack_key="glacier_neg", kaggle_filename=True, notebook_copy_tag="glacier_neg"),
    OptionSpec("glacier_neg_simulations", "glacier", None, "path_list"),
    OptionSpec("glacier_neg_instrument", "glacier", "timsTOF", "choice", choices=GLACIER_NEG_INSTRUMENTS, notebook_const="GLACIER_NEG_INSTRUMENT"),
    OptionSpec("glacier_neg_cache", "glacier", None, "path"),
    OptionSpec("glacier_neg_mode", "glacier", "mh35", "choice", choices=GLACIER_NEG_MODES, notebook_const="GLACIER_NEG_MODE"),
    OptionSpec("glacier_neg_null_energy", "glacier", "35ev", "choice", choices=GLACIER_NEG_NULL_ENERGIES, notebook_const="GLACIER_NEG_NULL_ENERGY"),
    OptionSpec("glacier_energy_match", "glacier", False, "bool", notebook_const="GLACIER_ENERGY_MATCH"),
    OptionSpec("glacier_null_energy", "glacier", "35ev", "choice", choices=GLACIER_NULL_ENERGIES, notebook_const="GLACIER_NULL_ENERGY"),
    OptionSpec("glacier_merge_mode", "glacier", "bpi", "choice", choices=GLACIER_MERGE_MODES, notebook_const="GLACIER_MERGE_MODE"),
    OptionSpec("glacier_metric", "glacier", "cosine", "choice", choices=GLACIER_METRICS, notebook_const="GLACIER_METRIC"),
    OptionSpec("glacier_metric_scope", "glacier", "all", "choice", choices=GLACIER_METRIC_SCOPES, notebook_const="GLACIER_METRIC_SCOPE"),
    OptionSpec("glacier_entropy_weight", "glacier", 0.5, "float", min_val=0.0, max_val=1.0, notebook_const="GLACIER_ENTROPY_WEIGHT"),
    # --- library ---
    OptionSpec("library_mode", "library", "legacy", "choice", choices=LIBRARY_MODES, notebook_const="LIBRARY_MODE"),
    OptionSpec("library_metric", "library", "entropy", "choice", choices=LIBRARY_METRICS, notebook_const="LIBRARY_METRIC"),
    OptionSpec("library_cross_adduct", "library", True, "bool", notebook_const="LIBRARY_CROSS_ADDUCT", kaggle_flag="--no-library-cross-adduct"),
    OptionSpec("library_min_matched", "library", 2, "int", min_val=0, notebook_const="LIBRARY_MIN_MATCHED"),
    OptionSpec("library_cutoff", "library", None, "float", min_val=0.0, max_val=1.0, notebook_const="LIBRARY_CUTOFF", help="override base library promotion cutoff (None uses score.CUTOFF=0.70)"),
    OptionSpec("library_light_cutoff", "library", None, "float", min_val=0.0, max_val=1.0, notebook_const="LIBRARY_LIGHT_CUTOFF", help="override library promotion cutoff for light precursors <= library_light_precursor_mz (None=off)"),
    OptionSpec("library_light_precursor_mz", "library", 350.0, "float", min_val=0.0, min_strict=True, notebook_const="LIBRARY_LIGHT_PRECURSOR_MZ", help="precursor m/z ceiling (Da) for library_light_cutoff"),
    OptionSpec("library_polarity_blend", "library", 1.0, "float", min_val=0.0, max_val=1.0, notebook_const="LIBRARY_POLARITY_BLEND", help="cross-polarity blend weight w*max+(1-w)*min when both polarities have visible refs (1.0=max)"),
    OptionSpec("library_min_linear_cosine", "library", 0.0, "float", min_val=0.0, max_val=1.0, notebook_const="LIBRARY_MIN_LINEAR_COSINE", help="minimum precursor-stripped unweighted linear fragment cosine per pair (0.0=off)"),
    OptionSpec("library_tie_band", "library", 0.0, "float", min_val=0.0, notebook_const="LIBRARY_TIE_BAND"),
    OptionSpec("library_promotion_guard", "library", None, "choice", choices=LIBRARY_PROMOTION_GUARDS, notebook_const="LIBRARY_PROMOTION_GUARD", help="optional neural-guarded library promotion policy (None/none=off; a4b_dem_b2_s25_t95=finite bonus 2.0+25*(lib-cut) below 0.95)"),
    OptionSpec("lib_weight", "library", 25.0, "float", min_val=0.0, notebook_const="LIB_WEIGHT"),
    OptionSpec("lib_floor", "library", 0.45, "float", min_val=0.0, max_val=1.0, notebook_const="LIB_FLOOR"),
    OptionSpec("multi_adduct_bonus", "library", 2.0, "float", min_val=0.0, notebook_const="MULTI_ADDUCT_BONUS"),
    # --- shortlist ---
    OptionSpec("npflag_before_shortlist", "shortlist", None, "bool_opt", notebook_const="NPFLAG_BEFORE_SHORTLIST"),
    OptionSpec("npflag_shortlist_scale", "shortlist", None, "float", min_val=0.0, max_val=1.0, min_strict=True, notebook_const="NPFLAG_SHORTLIST_SCALE"),
    OptionSpec("shortlist_size", "shortlist", None, "int", min_val=25, notebook_const="SHORTLIST_SIZE"),
    OptionSpec("shortlist_adaptive_threshold", "shortlist", None, "int", min_val=1, notebook_const="SHORTLIST_ADAPTIVE_THRESHOLD"),
    OptionSpec("shortlist_large_size", "shortlist", None, "int", min_val=25, notebook_const="SHORTLIST_LARGE_SIZE"),
    OptionSpec("shortlist_strategy", "shortlist", None, "choice", choices=SHORTLIST_STRATEGIES, stage_only=True),
    OptionSpec("shortlist_pubchem", "shortlist", None, "int", min_val=1, stage_only=True),
    OptionSpec("shortlist_max_annotated", "shortlist", None, "int", min_val=1, stage_only=True),
    OptionSpec("shortlist_zero_prior_probe", "shortlist", False, "bool", notebook_const="SHORTLIST_ZERO_PRIOR_PROBE", help="Probe 2 (preshortlist-rescues-only): save S_base to base_shortlist_keys.parquet, run Stage-2 once on zero-prior top-K shortlist, disable deep_reach & library promotion"),
    # --- formula & isomer ---
    OptionSpec("ppm", "formula", None, "float", notebook_default=10.0, min_val=0.0, max_val=1000.0, min_strict=True, notebook_const="FORMULA_PPM", stage_target="formula"),
    OptionSpec("timstof_ppm_offset", "formula", 0.0, "float", min_val=-100.0, max_val=100.0, notebook_const="TIMSTOF_PPM_OFFSET", stage_target="formula"),
    OptionSpec("formula_rank_mode", "formula", "legacy", "choice", choices=FORMULA_RANK_MODES, notebook_const="FORMULA_RANK_MODE", stage_target="formula_rank"),
    OptionSpec("chance_window", "formula", None, "float", min_val=0.0, min_strict=True, stage_target="formula_rank"),
    OptionSpec("density_prior", "formula", None, "float", min_val=0.0, stage_target="formula_rank"),
    OptionSpec("ppm_penalty_free", "formula", None, "float", min_val=0.0, stage_target="formula_rank"),
    OptionSpec("ppm_penalty_slope", "formula", None, "float", min_val=0.0, stage_target="formula_rank"),
    OptionSpec("ppm_penalty_cap", "formula", None, "float", min_val=0.0, stage_target="formula_rank"),
    OptionSpec("top_high_mw", "isomer", None, "int", min_val=1, kaggle_min_val=100, notebook_const="TOP_HIGH_MW", stage_target="formula_to_isomer"),
    OptionSpec("high_mw_threshold", "isomer", 500.0, "float", min_val=0.0, min_strict=True, notebook_const="HIGH_MW_THRESHOLD", stage_target="formula_to_isomer"),
    # --- listnet & e180 ---
    OptionSpec("listnet_model", "combiner", None, "path", notebook_const="LISTNET_MODEL", kaggle_filename=True, notebook_copy_tag="listnet_model"),
    OptionSpec("e180_exclude_keys", "library", None, "path", notebook_const="E180_EXCLUDE_KEYS", kaggle_filename=True, notebook_copy_tag="e180_exclude_keys"),
    # --- flare ---
    OptionSpec("flare_checkpoint", "flare", None, "path", notebook_const="FLARE", stack_key="flare", kaggle_filename=True, notebook_copy_tag="flare"),
    OptionSpec("flare_weight", "flare", 0.50, "float", min_val=0.0, max_val=1.0, min_strict=True, notebook_const="FLARE_WEIGHT"),
    OptionSpec("flare_scale", "flare", 1.7380, "float", min_val=0.0, min_strict=True, notebook_const="FLARE_SCALE"),
    OptionSpec("flare_renorm", "flare", 1.1110, "float", min_val=0.0, min_strict=True, notebook_const="FLARE_RENORM"),
    OptionSpec("flare_mode", "flare", "combined", "choice", choices=FLARE_MODES, notebook_const="FLARE_MODE"),
    OptionSpec("flare_adduct_weights", "flare", None, "choice", choices=ADDUCT_WEIGHT_PRESETS, notebook_const="FLARE_ADDUCT_WEIGHTS"),
    OptionSpec("flare_v2_checkpoint", "flare", None, "path", notebook_const="FLARE_V2", stack_key="flare_v2", kaggle_filename=True, notebook_copy_tag="flare_v2"),
    OptionSpec("flare_v2_weight", "flare", 0.50, "float", min_val=0.0, max_val=1.0, notebook_const="FLARE_V2_WEIGHT"),
    OptionSpec("flare_v2_scale", "flare", 1.0, "float", min_val=0.0, min_strict=True, notebook_const="FLARE_V2_SCALE"),
    OptionSpec("flare_v2_adduct_weights", "flare", None, "choice", choices=ADDUCT_WEIGHT_PRESETS, notebook_const="FLARE_V2_ADDUCT_WEIGHTS"),
    OptionSpec("flare_strip_stereo", "flare", False, "bool", notebook_const="FLARE_STRIP_STEREO"),
    OptionSpec("flare_instrument_override", "flare", None, "choice", choices=FLARE_INSTRUMENTS, notebook_const="FLARE_INSTRUMENT_OVERRIDE"),
    OptionSpec("flare_scores", "flare", None, "path", stage_only=True),
    OptionSpec("flare_v2_scores", "flare", None, "path", stage_only=True),
    OptionSpec("flare_cache", "flare", None, "path", stage_only=True, help="FLARE score cache dir (None=OUT/flare/cache locally; off/none/False disables)"),
    # --- combiner_v2 & aprior ---
    OptionSpec("spectral_combiner_v2", "combiner", None, "path", notebook_const="SPECTRAL_COMBINER_V2", kaggle_filename=True, notebook_copy_tag="spectral_combiner_v2"),
    OptionSpec("aprior_model", "combiner", None, "path", notebook_const="APRIOR_MODEL", kaggle_filename=True, notebook_copy_tag="aprior_model"),
    OptionSpec("aprior_weight", "combiner", None, "float", min_val=0.0, notebook_const="APRIOR_WEIGHT"),
    # --- iceberg ---
    OptionSpec("iceberg_checkpoint", "iceberg", None, "path", notebook_const="ICEBERG", stack_key="iceberg", kaggle_filename=True, notebook_copy_tag="iceberg"),
    OptionSpec("iceberg_mode", "iceberg", "ensemble", "choice", choices=ICEBERG_MODES, notebook_const="ICEBERG_MODE"),
    OptionSpec("iceberg_weight", "iceberg", 0.35, "float", min_val=0.0, max_val=1.0, min_strict=True, notebook_const="ICEBERG_WEIGHT"),
    OptionSpec("iceberg_scale", "iceberg", 1.0, "float", min_val=0.0, min_strict=True, notebook_const="ICEBERG_SCALE"),
    OptionSpec("iceberg_instrument", "iceberg", "timsTOF", "choice", choices=ICEBERG_INSTRUMENTS, notebook_const="ICEBERG_INSTRUMENT"),
    OptionSpec("iceberg_metric", "iceberg", "hybrid", "choice", choices=ICEBERG_METRICS, notebook_const="ICEBERG_METRIC"),
    OptionSpec("iceberg_entropy_weight", "iceberg", 0.5, "float", min_val=0.0, max_val=1.0, notebook_const="ICEBERG_ENTROPY_WEIGHT"),
    OptionSpec("iceberg_energy_match", "iceberg", False, "bool", notebook_const="ICEBERG_ENERGY_MATCH"),
    OptionSpec("iceberg_null_energy", "iceberg", "35ev", "choice", choices=ICEBERG_NULL_ENERGIES, notebook_const="ICEBERG_NULL_ENERGY"),
    OptionSpec("iceberg_max_nodes", "iceberg", 100, "int", min_val=1, notebook_const="ICEBERG_MAX_NODES"),
    OptionSpec("iceberg_simulations", "iceberg", None, "path_list"),
    OptionSpec("iceberg_cache", "iceberg", None, "path"),
    OptionSpec("iceberg_scores", "iceberg", None, "path", stage_only=True),
    # --- forensic 0-CU & meta_reranker ---
    OptionSpec("loss_weight_floor", "combiner", None, "float", min_val=-1e6, max_val=1e6, notebook_const="LOSS_WEIGHT_FLOOR"),
    OptionSpec("fragment_rules_v2", "combiner", False, "bool", notebook_const="FRAGMENT_RULES_V2"),
    OptionSpec("ranker_combine", "ranker", None, "choice", choices=RANKER_COMBINE_MODES, notebook_const="RANKER_COMBINE"),
    OptionSpec("ranker_instrument_override", "ranker", None, "choice", choices=INSTRUMENT_OVERRIDES, notebook_const="RANKER_INSTRUMENT_OVERRIDE"),
    OptionSpec("npobt_before_shortlist", "shortlist", None, "bool_opt", notebook_const="NPOBT_BEFORE_SHORTLIST"),
    OptionSpec("shortlist_annotated_quota", "shortlist", None, "int", min_val=1, notebook_const="SHORTLIST_ANNOTATED_QUOTA"),
    OptionSpec("glacier_batch_size", "glacier", None, "int", min_val=1, notebook_const="GLACIER_BATCH_SIZE"),
    OptionSpec("glacier_ion_loss_mode", "glacier", "legacy", "choice", choices=GLACIER_ION_LOSS_MODES, notebook_const="GLACIER_ION_LOSS_MODE"),
    OptionSpec("e180_library_policy", "library", None, "choice", choices=E180_LIBRARY_POLICIES, notebook_const="E180_LIBRARY_POLICY"),
    OptionSpec("e180_high_gate_cutoff", "library", 0.90, "float", min_val=0.0, max_val=1.0, notebook_const="E180_HIGH_GATE_CUTOFF"),
    OptionSpec("e180_high_gate_min_matched", "library", 4, "int", min_val=0, notebook_const="E180_HIGH_GATE_MIN_MATCHED"),
    OptionSpec("meta_reranker", "combiner", None, "path", notebook_const="META_RERANKER", kaggle_filename=True, notebook_copy_tag="meta_reranker"),
    OptionSpec("batch_delta_net", "combiner", False, "bool", notebook_const="BATCH_DELTA_NET"),
    # --- Track 2A grounded virtual natural products ---
    OptionSpec("virtual_np_kmax", "combiner", 0, "int", min_val=0, max_val=2, notebook_const="VIRTUAL_NP_KMAX"),
    OptionSpec("virtual_np_min_place", "combiner", 4, "int", min_val=3, notebook_const="VIRTUAL_NP_MIN_PLACE"),
    OptionSpec("virtual_np_min_admit_modcos", "combiner", 0.65, "float", min_val=0.0, max_val=1.0, notebook_const="VIRTUAL_NP_MIN_ADMIT_MODCOS"),
    OptionSpec("virtual_np_sp_slot_margin", "combiner", 1.0, "float", min_val=-1e6, max_val=1e6, notebook_const="VIRTUAL_NP_SP_SLOT_MARGIN"),
    OptionSpec("virtual_np_min_sp_vs_known_top", "combiner", -2.0, "float", min_val=-1e6, max_val=1e6, notebook_const="VIRTUAL_NP_MIN_SP_VS_KNOWN_TOP"),
    OptionSpec("virtual_np_modcos_tier_weight", "combiner", 6.0, "float", min_val=0.0, max_val=1e6, notebook_const="VIRTUAL_NP_MODCOS_TIER_WEIGHT"),
    # --- Track 3 Item 5 unified deep reach (vnp_1step + vnp_2step + regio_swap, kmax<=2) ---
    OptionSpec("deep_reach", "combiner", False, "bool", notebook_const="DEEP_REACH"),
    OptionSpec("deep_reach_kmax", "combiner", 2, "int", min_val=1, max_val=2, notebook_const="DEEP_REACH_KMAX"),
    OptionSpec("deep_reach_min_place", "combiner", 4, "int", min_val=3, notebook_const="DEEP_REACH_MIN_PLACE"),
    OptionSpec("deep_reach_min_vnp1_modcos", "combiner", 0.65, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_MIN_VNP1_MODCOS"),
    OptionSpec("deep_reach_min_vnp2_modcos", "combiner", 0.68, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_MIN_VNP2_MODCOS"),
    OptionSpec("deep_reach_vnp1_sp_margin", "combiner", -2.0, "float", min_val=-1e6, max_val=1e6, notebook_const="DEEP_REACH_VNP1_SP_MARGIN"),
    OptionSpec("deep_reach_vnp2_sp_margin", "combiner", -1.0, "float", min_val=-1e6, max_val=1e6, notebook_const="DEEP_REACH_VNP2_SP_MARGIN"),
    OptionSpec("deep_reach_regio_sp_margin", "combiner", 1.5, "float", min_val=-1e6, max_val=1e6, notebook_const="DEEP_REACH_REGIO_SP_MARGIN"),
    OptionSpec("deep_reach_sp_slot_margin", "combiner", 1.0, "float", min_val=-1e6, max_val=1e6, notebook_const="DEEP_REACH_SP_SLOT_MARGIN"),
    # --- Track 2 Unified Reach v2 (flare_v2 Stage-1, glyco_recomb, mmp_edit, LocalIsomerSpecialist) ---
    OptionSpec("deep_reach_stage1_mode", "combiner", "ens4", "choice", choices=DEEP_REACH_STAGE1_MODES, notebook_const="DEEP_REACH_STAGE1_MODE"),
    OptionSpec("deep_reach_vnp1_cap", "combiner", 4, "int", min_val=0, notebook_const="DEEP_REACH_VNP1_CAP"),
    OptionSpec("deep_reach_vnp2_cap", "combiner", 2, "int", min_val=0, notebook_const="DEEP_REACH_VNP2_CAP"),
    OptionSpec("deep_reach_regio_cap", "combiner", 2, "int", min_val=0, notebook_const="DEEP_REACH_REGIO_CAP"),
    OptionSpec("deep_reach_glyco_recomb", "combiner", False, "bool", notebook_const="DEEP_REACH_GLYCO_RECOMB"),
    OptionSpec("deep_reach_mmp_edit", "combiner", False, "bool", notebook_const="DEEP_REACH_MMP_EDIT"),
    OptionSpec("deep_reach_mmp_lib", "combiner", None, "path", notebook_const="DEEP_REACH_MMP_LIB", kaggle_filename=True, notebook_copy_tag="deep_reach_mmp_lib"),
    OptionSpec("deep_reach_specialist_dir", "combiner", None, "path", notebook_const="DEEP_REACH_SPECIALIST_DIR", kaggle_filename=True, notebook_copy_tag="deep_reach_specialist_dir"),
    OptionSpec("deep_reach_specialist_prob_threshold", "combiner", 0.12, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_SPECIALIST_PROB_THRESHOLD"),
    OptionSpec("deep_reach_regio_slot_margin", "combiner", 2.5, "float", min_val=-1e6, max_val=1e6, notebook_const="DEEP_REACH_REGIO_SLOT_MARGIN"),
    OptionSpec("deep_reach_specialist_tier3_prob", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_SPECIALIST_TIER3_PROB", help="specialist probability for a generated candidate at place 3 (None=off)"),
    OptionSpec("deep_reach_specialist_tier3_margin", "combiner", None, "float", min_val=0.0, max_val=1e6, notebook_const="DEEP_REACH_SPECIALIST_TIER3_MARGIN", help="margin over the place-3 known when larger than the slot margin (None=the slot margin)"),
    OptionSpec("deep_reach_specialist_tier2_prob", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_SPECIALIST_TIER2_PROB", help="specialist probability for a generated candidate at place 2 (None=off; >= tier3_prob)"),
    OptionSpec("deep_reach_specialist_tier2_margin", "combiner", None, "float", min_val=0.0, max_val=1e6, notebook_const="DEEP_REACH_SPECIALIST_TIER2_MARGIN", help="margin over the place-2 known (None=the policy's 2.0); needs tier2_prob"),
    # --- Reach v4 unlocked placement (#57 Tier-1 Place-1 on !promoted + adaptive tail kmax in Places >= 6) ---
    OptionSpec("deep_reach_specialist_tier1_prob", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_SPECIALIST_TIER1_PROB", help="specialist probability for uncapped multi-parent Tier-1 place-1 promotion on !promoted queries (None=off; #57)"),
    OptionSpec("deep_reach_specialist_tier1_margin", "combiner", None, "float", min_val=0.0, max_val=1e6, notebook_const="DEEP_REACH_SPECIALIST_TIER1_MARGIN", help="sp_plus_f margin over max_known_sp and place-1 known for Tier-1 promotion (None=policy default 2.5); needs tier1_prob"),
    OptionSpec("deep_reach_tail_kmax", "combiner", None, "int", min_val=2, max_val=6, notebook_const="DEEP_REACH_TAIL_KMAX", help="adaptive tail kmax (2..6) in Places >= tail_min_place on !promoted queries (None=off)"),
    OptionSpec("deep_reach_tail_prob_threshold", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_TAIL_PROB_THRESHOLD", help="specialist probability threshold for adaptive tail slots (None=policy default 0.04); needs tail_kmax"),
    OptionSpec("deep_reach_tail_min_place", "combiner", None, "int", min_val=6, max_val=25, notebook_const="DEEP_REACH_TAIL_MIN_PLACE", help="earliest 1-based rank (>=6) for adaptive tail slots (None=policy default 8); needs tail_kmax"),
    OptionSpec("deep_reach_tail_slot_margin", "combiner", None, "float", min_val=-1e6, max_val=1e6, notebook_const="DEEP_REACH_TAIL_SLOT_MARGIN", help="pure zero-prior spectral insertion margin for adaptive tail slots (None=policy default 0.0); needs tail_kmax"),
    OptionSpec("deep_reach_shift_specialist_dir", "combiner", None, "path", notebook_const="DEEP_REACH_SHIFT_SPECIALIST_DIR", kaggle_filename=True, notebook_copy_tag="deep_reach_shift_specialist_dir", help="optional #36 v1_shift pure-NumPy specialist dir ensembled with deep_reach_specialist_dir (None=off)"),
    OptionSpec("deep_reach_shift_blend_weight", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_SHIFT_BLEND_WEIGHT", help="ensemble weight alpha for #36 v1_shift specialist: (1-alpha)*p_v1 + alpha*p_v1_shift (None=0.5); needs shift_specialist_dir"),
    # --- W14 T15 Multi-Condition Specialist v3 & T35 Bayes Expected-MRR Rank-1..25 Allocator ---
    OptionSpec("deep_reach_multicond_specialist_dir", "combiner", None, "path", notebook_const="DEEP_REACH_MULTICOND_SPECIALIST_DIR", kaggle_filename=True, notebook_copy_tag="deep_reach_multicond_specialist_dir", help="optional T15 Specialist v3 pure-NumPy JSON dir (None=off)"),
    OptionSpec("deep_reach_bayes_allocator_file", "combiner", None, "path", notebook_const="DEEP_REACH_BAYES_ALLOCATOR_FILE", kaggle_filename=True, notebook_copy_tag="deep_reach_bayes_allocator_file", help="optional T35 pure-NumPy BayesSlotAllocator JSON for expected-MRR@25 allocation (None=off)"),
    # --- W12 Idea #59 isolated-fallback GLACIER v2 predicted unmeasured COCONUT 2.0 parents ---
    OptionSpec("deep_reach_predicted_parent_store", "combiner", None, "path", notebook_const="DEEP_REACH_PREDICTED_PARENT_STORE", kaggle_filename=True, notebook_copy_tag="deep_reach_predicted_parent_store", help="optional #59 GLACIER v2 predicted unmeasured COCONUT 2.0 parent Parquet (pos and/or neg; None=off)"),
    OptionSpec("deep_reach_predicted_parent_min_modcos", "combiner", 0.60, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_PREDICTED_PARENT_MIN_MODCOS", help="minimum parent modified cosine for #59 predicted-parent isolated fallback"),
    OptionSpec("deep_reach_predicted_parent_k", "combiner", 20, "int", min_val=1, max_val=64, notebook_const="DEEP_REACH_PREDICTED_PARENT_K", help="FLARE v2 top-K candidate cap per molecule for #59 predicted-parent isolated fallback"),
    OptionSpec("deep_reach_predicted_parent_min_place", "combiner", 4, "int", min_val=4, max_val=25, notebook_const="DEEP_REACH_PREDICTED_PARENT_MIN_PLACE", help="earliest 1-based rank for #59 predicted-parent isolated fallback (4=fb_lt2_mc60_k20, 8=tail-only)"),
    OptionSpec("deep_reach_predicted_parent_metric", "combiner", "modcos", "str", choices=("modcos", "hybrid_60_mp"), notebook_const="DEEP_REACH_PREDICTED_PARENT_METRIC", help="parent similarity metric for #59 predicted-parent fallback (modcos=legacy, hybrid_60_mp=0.50*mc+0.35*me+0.15*mp12)"),
    OptionSpec("deep_reach_predicted_parent_max_parents", "combiner", 12, "int", min_val=1, max_val=40, notebook_const="DEEP_REACH_PREDICTED_PARENT_MAX_PARENTS", help="max unique COCONUT parents expanded per molecule for #59 predicted-parent fallback (12=legacy, 20=p59v2)"),
    # --- W12 Idea #22 isolated-fallback parent-grounded formula rescue ---
    OptionSpec("deep_reach_formula_rescue", "combiner", False, "bool", notebook_const="DEEP_REACH_FORMULA_RESCUE", help="enable #22 parent-grounded formula rescue strictly in isolated fallback (!promoted & n_live<2)"),
    OptionSpec("deep_reach_formula_rescue_min_modcos", "combiner", 0.68, "float", min_val=0.0, max_val=1.0, notebook_const="DEEP_REACH_FORMULA_RESCUE_MIN_MODCOS", help="minimum parent modified cosine for #22 formula-rescue isolated fallback"),
    OptionSpec("deep_reach_formula_rescue_cap", "combiner", 16, "int", min_val=1, max_val=64, notebook_const="DEEP_REACH_FORMULA_RESCUE_CAP", help="max net-new #22 formula-rescue candidates per molecule before Stage-2 scoring"),
    OptionSpec("deep_reach_formula_rescue_min_place", "combiner", 4, "int", min_val=4, max_val=25, notebook_const="DEEP_REACH_FORMULA_RESCUE_MIN_PLACE", help="earliest 1-based rank for #22 formula-rescue isolated fallback (4=tiered, 8=tail-only)"),
    # --- W9-E Track 2 reach & formula hygiene (#51a e180 parent exclusion, #51b gated >400 Da novel-formula rescue) ---
    OptionSpec("reach_exclude_e180_parents", "combiner", False, "bool", notebook_const="REACH_EXCLUDE_E180_PARENTS", help="exclude e180_only_keys.npy synthetic parents from RefParentIndex before parent ranking/capping (#51a)"),
    OptionSpec("reach_novel_formula_rescue", "combiner", False, "bool", notebook_const="REACH_NOVEL_FORMULA_RESCUE", help="propose gated >400 Da parent+delta novel formulas when n_known_formulas==0 or novel_llr>best_known_llr (#51b)"),
    OptionSpec("reach_novel_formula_min_mass", "combiner", 400.0, "float", min_val=0.0, max_val=5000.0, notebook_const="REACH_NOVEL_FORMULA_MIN_MASS", help="minimum neutral mass (Da) to trigger novel-formula rescue (#51b)"),
    OptionSpec("reach_novel_formula_min_modcos", "combiner", 0.65, "float", min_val=0.0, max_val=1.0, notebook_const="REACH_NOVEL_FORMULA_MIN_MODCOS", help="minimum parent modified cosine for novel-formula proposal (#51b)"),
    OptionSpec("reach_novel_formula_max_formulas", "combiner", 2, "int", min_val=1, max_val=5, notebook_const="REACH_NOVEL_FORMULA_MAX_FORMULAS", help="maximum novel formulas proposed per triggered molecule (#51b)"),
    OptionSpec("extra_reference_parquet", "combiner", None, "path", notebook_const="EXTRA_REFERENCE_PARQUET", kaggle_filename=True, notebook_copy_tag="extra_reference_parquet"),
    # --- W13-C1 Subformula-Ranker + 5286-bit FP dual-head neural channel ---
    OptionSpec("subformula_ranker_file", "combiner", None, "path", notebook_const="SUBFORMULA_RANKER_FILE", kaggle_filename=True, notebook_copy_tag="subformula_ranker_file", help="optional W13-C1 Subformula-Ranker checkpoint path/filename (None=off)"),
    OptionSpec("w13c1_extra_checkpoints", "combiner", None, "path_list", notebook_const="W13C1_EXTRA_CHECKPOINTS", kaggle_filename=True, notebook_copy_tag="w13c1_extra_checkpoints", help="optional extra W13-C1 checkpoints for per-query z-score-calibrated multi-seed ensemble (None=off)"),
    OptionSpec("subformula_ranker_weight", "combiner", 0.0, "float", min_val=0.0, max_val=1.0, notebook_const="SUBFORMULA_RANKER_WEIGHT", help="non-negative W13-C1 spectral blend weight relative to std(sp_sl) under exact per-mol variance-lock (0.0=no-op)"),
    OptionSpec("subformula_ranker_h1_frac", "combiner", 0.25, "float", min_val=0.0, max_val=1.0, notebook_const="SUBFORMULA_RANKER_H1_FRAC", help="Head-1 FP BCE fraction in W13-C1 blend: (1-f)*z_h2 + f*z_h1_bce (default 0.25 = h75_25)"),
    # --- W14 T07/T08 W13-C1 bugfixes + conditional variance-locked blending ---
    OptionSpec("w13c1_use_per_candidate_formula", "combiner", False, "bool", notebook_const="W13C1_USE_PER_CANDIDATE_FORMULA", help="T07: group shortlisted candidates by RDKit neutral formula F_k before W13-C1 tokenization"),
    OptionSpec("w13c1_infer_missing_adduct", "combiner", False, "bool", notebook_const="W13C1_INFER_MISSING_ADDUCT", help="T07: infer missing/unknown adduct from precursor m/z and neutral formula (51-vocab guarded)"),
    OptionSpec("w13c1_cond_weight_mode", "combiner", "uniform", "choice", choices=W13C1_COND_WEIGHT_MODES, notebook_const="W13C1_COND_WEIGHT_MODE", help="T08: per-molecule conditional W13-C1 weight mode (uniform, mol_top1_pubchem, mol_top3_pubchem_frac)"),
    OptionSpec("w13c1_weight", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="W13C1_WEIGHT", help="T08: optional base W13-C1 weight override (None uses subformula_ranker_weight)"),
    OptionSpec("w13c1_weight_pubchem", "combiner", None, "float", min_val=0.0, max_val=1.0, notebook_const="W13C1_WEIGHT_PUBCHEM", help="T08: elevated W13-C1 weight for PubChem-only shortlist leaders under conditional blend"),
    # --- W14 T27 External 0-isomer library gap-fill overlay ---
    OptionSpec("extlib_gapfill_parquet", "library", None, "path", notebook_const="EXTLIB_GAPFILL_PARQUET", kaggle_filename=True, notebook_copy_tag="extlib_gapfill_parquet", help="T27: optional 0-isomer external library gap-fill parquet (fires ONLY on molecules with zero primary library promotions)"),
    OptionSpec("extlib_gapfill_cutoff", "library", 0.82, "float", min_val=0.0, max_val=1.0, notebook_const="EXTLIB_GAPFILL_CUTOFF", help="T27: high-gate similarity cutoff for extlib_gapfill_parquet (default 0.82)"),
    OptionSpec("extlib_gapfill_min_matched", "library", 4, "int", min_val=0, notebook_const="EXTLIB_GAPFILL_MIN_MATCHED", help="T27: minimum matched peaks for extlib_gapfill_parquet (default 4)"),
    OptionSpec("anacross_checkpoints", "combiner", None, "path_list", notebook_const="ANACROSS_CHECKPOINTS", kaggle_filename=True, notebook_copy_tag="anacross_checkpoints", help="F7-AnaCross checkpoints (multi-seed, 1.25x spread-calibrated mean; None=off)"),
    OptionSpec("anacross_ref_structs", "combiner", None, "path", notebook_const="ANACROSS_REF_STRUCTS", kaggle_filename=True, notebook_copy_tag="anacross_ref_structs", help="F7-AnaCross reference structure table (ref_structs_v1.parquet)"),
    OptionSpec("anacross_ref_meta", "combiner", None, "path", notebook_const="ANACROSS_REF_META", kaggle_filename=True, notebook_copy_tag="anacross_ref_meta", help="F7-AnaCross compact reference metadata (ref_meta.npz, build_ref_meta.py)"),
    OptionSpec("anacross_weight", "combiner", 0.0, "float", min_val=0.0, max_val=5.0, notebook_const="ANACROSS_WEIGHT", help="F7-AnaCross blend weight under the exact per-molecule variance lock (0.0=off)"),
    OptionSpec("anacross_blend_mode", "combiner", "raw", "choice", choices=("raw", "zscore"), notebook_const="ANACROSS_BLEND_MODE", help="F7-AnaCross blend: raw potential or within-molecule z-score x std(sp_base)"),
    OptionSpec("c3_placer_config", "combiner", None, "path", notebook_const="C3_PLACER_CONFIG", kaggle_filename=True, notebook_copy_tag="c3_placer", help="W16 Big 1C Class 3 placer bundle config JSON (pipeline/c3_placer/live_stage.py; needs deep_reach; None=off)"),
    OptionSpec("dreams_ana_config", "combiner", None, "path", notebook_const="DREAMS_ANA_CONFIG", kaggle_filename=True, notebook_copy_tag="dreams_ana", help="W18B DreaMS-Ana v2 bundle config JSON (index + DreaMS/MS2DS2 ckpts + ΔFormula/LogSumExp params; None=off)"),
    OptionSpec("dreams_ana_weight", "combiner", 0.0, "float", min_val=0.0, max_val=5.0, notebook_const="DREAMS_ANA_WEIGHT", help="W18B DreaMS-Ana v2 variance-locked blend weight (0.0=off)"),
    OptionSpec("multispec_pool_mode", "combiner", "linear", "choice", choices=("linear", "lse_v1"), notebook_const="MULTISPEC_POOL_MODE", help="W18 multi-spectrum scan pooling across cross-spectrum matchers (linear=legacy; lse_v1=adduct-weighted LSE on ens4/FLARE/F7-AnaCross + formate_equal on W13-C1, GLACIER v2 unchanged)"),
    OptionSpec("idf_modcos_tables", "combiner", None, "path", notebook_const="IDF_MODCOS_TABLES", kaggle_filename=True, notebook_copy_tag="idf_modcos_tables", help="W18B IDF-ModCos-Ana diagnostic-peak/NL IDF tables NPZ (0.23 MB; None=off)"),
    OptionSpec("idf_modcos_weight", "combiner", 0.0, "float", min_val=0.0, max_val=5.0, notebook_const="IDF_MODCOS_WEIGHT", help="W18B IDF-ModCos-Ana variance-locked blend weight (0.0=off)"),
    OptionSpec("idf_modcos_mode", "combiner", "armC_sqrt_mz", "choice", choices=("armC_sqrt_mz", "sqrt", "mz05", "armC_sqrt_mz_keep1"), notebook_const="IDF_MODCOS_MODE", help="W18B IDF-ModCos-Ana intensity/mass branch (armC_sqrt_mz, sqrt, mz05, armC_sqrt_mz_keep1)"),
    OptionSpec("fiora_v2_checkpoint", "combiner", None, "path", notebook_const="FIORA_V2_CHECKPOINT", kaggle_filename=True, notebook_copy_tag="fiora_v2_checkpoint", help="W18B FIORA-timsTOF v2 forward-physics checkpoint path/filename (None=off)"),
    OptionSpec("fiora_v2_weight", "combiner", 0.0, "float", min_val=0.0, max_val=1.0, notebook_const="FIORA_V2_WEIGHT", help="FIORA-timsTOF v2 forward-slot alpha inside combiner_v2's glacier slot (stdR==1.0, 0.0=off)"),
    OptionSpec("fiora_v2_metric", "combiner", "entropy", "choice", choices=("entropy", "hybrid", "cosine"), notebook_const="FIORA_V2_METRIC", help="FIORA-timsTOF v2 spectral similarity metric (entropy, hybrid, cosine)"),
    OptionSpec("fiora_v2_max_spectra", "combiner", 16, "int", min_val=1, max_val=64, notebook_const="FIORA_V2_MAX_SPECTRA", help="max query spectra per molecule scored by FIORA-timsTOF v2 (default 16)"),
    OptionSpec("fiora_g3_checkpoint", "combiner", None, "path", notebook_const="FIORA_G3_CHECKPOINT", kaggle_filename=True, notebook_copy_tag="fiora_g3_checkpoint", help="W29A FIORA-Graphormer v3 Stage-1.5 checkpoint path/filename (None=off)"),
    OptionSpec("fiora_g3_weight", "combiner", 0.0, "float", min_val=0.0, max_val=1.0, notebook_const="FIORA_G3_WEIGHT", help="W29A FIORA-Graphormer v3 dedicated combiner_v2 channel weight on non-Na/K queries (stdR==1.0, 0.0=off)"),
    OptionSpec("extra_forward_spec", "combiner", None, "path", notebook_const="EXTRA_FORWARD_SPEC", kaggle_filename=True, notebook_copy_tag="extra_forward_spec", help="W36A declarative multi-forward spec JSON (glacier_slot or combiner_v2; None=off)"),
    OptionSpec("mass_vnp_dir", "combiner", None, "path", notebook_const="MASS_VNP_DIR", kaggle_filename=True, notebook_copy_tag="mass_vnp", help="W19A exact-mass 1-step VNP asset directory (clean_parents.parquet, lib_consensus.npz, rxn_logodds.json; None=off)"),
    OptionSpec("mass_vnp_mode", "combiner", None, "choice", choices=("k1_r2r3_t30_k25", "k1_r2_t30_k25", "k1_r2r3_t30_k50", "k1_r2_t30_k50", "v2_k1_r2r3_t30_k25", "v2_cal_r1_r2r3_t30_k25", "v2_u2_k1_r2r3_t30_k25", "v2_u2_cal_r1_r2r3_t30_k25", "v2_u2_sufmax_cal_r1_t30", "v2_u2_sufmax_cal_r1_t20", "v2_u2_sufmax_k1", "v2_u2_c1_sufmax2_flag", "v2_u2_c1_sufmax2_frnt", "v2_u2_c1_sufmax2_t275", "v2_u2_c1_sufmax2_k1", "v2_u3b2_c1_sufmax2_flag", "v2_u3b2_c1_sufmax2_frnt", "v2_u3b2_c1_sufmax2_k1", "v2_u2_c1_r2r3_t30_k25", "v2_u3b2_c1_r2r3_t30_k25"), notebook_const="MASS_VNP_MODE", help="W19A/W20C/W24B/W26C/W27A/W29A/W30A placement mode (default k1_r2r3_t30_k25 when mass_vnp_dir is set)"),
)

SPEC_BY_KEY: dict[str, OptionSpec] = {s.key: s for s in OPTION_SPECS}
SPEC_BY_STACK_KEY: dict[str, OptionSpec] = {s.eff_stack_key: s for s in OPTION_SPECS if s.notebook_const is not None}
SPEC_BY_NOTEBOOK_CONST: dict[str, OptionSpec] = {s.notebook_const: s for s in OPTION_SPECS if s.notebook_const is not None}
STACK_SPECS: tuple[tuple[str, str, Any, str], ...] = tuple(
    (s.notebook_const, s.eff_stack_key, s.eff_notebook_default, s.eff_kaggle_flag)
    for s in OPTION_SPECS
    if s.notebook_const is not None
)
_GLACIER_STACK_KEYS: frozenset[str] = frozenset(k for _, k, _, _ in STACK_SPECS if k.startswith("glacier_"))
# --------------------------------------------------------------------------------------------- low-level validators
def _is_bool_like(val: Any) -> bool: return isinstance(val, bool) or type(val).__name__ in ("bool", "bool_")

def value_changed(val: Any, default: Any) -> bool:
    """True when `val` differs from `default`, treating bool vs int/float (False vs 0.0) as changed."""
    if _is_bool_like(val) != isinstance(default, bool):
        return True
    return bool(val != default)


def _validate_plain_filename(val: str, flag: str) -> str:
    if not val or val in (".", "..") or Path(val).name != val or any(ch in val for ch in ("/", "\\", "*", "?", "[", "]")):
        raise ValueError(f"{flag} {val!r}: must be a plain filename under /kaggle/input (no path separators or glob characters)")
    return val


def resolve_asset_path(val: Any, *, flag: str, kaggle_mode: bool, resolve_paths: bool = True, is_kaggle_asset: bool = False) -> Any:
    """Resolve optional symbolic path prefixes (`$INPUTS/`, `$ROOT/`, `$OUT/`) for local or Kaggle execution."""
    if val is None:
        return None
    if isinstance(val, Path):
        return _validate_plain_filename(str(val), flag) if (kaggle_mode and is_kaggle_asset) else str(val)
    if not isinstance(val, str):
        raise ValueError(f"{flag} {val!r}: expected string path or None")
    for prefix, base in _SYMBOLIC_ROOTS.items():
        if val.startswith(prefix + "/"):
            rel = val[len(prefix) + 1 :]
            if not rel or "\\" in rel or any(ch in rel for ch in ("*", "?", "[", "]")):
                raise ValueError(f"{flag} {val!r}: invalid symbolic asset path")
            parts = Path(rel).parts
            if not parts or any(p in ("", ".", "..") for p in parts):
                raise ValueError(f"{flag} {val!r}: symbolic asset path may not traverse parent directories")
            if kaggle_mode:
                return _validate_plain_filename(parts[-1], flag)
            return str(base / rel) if resolve_paths else val
    return _validate_plain_filename(val, flag) if (kaggle_mode and is_kaggle_asset) else val


def _parse_int(val: Any, flag: str, minimum: int | None = None, maximum: int | None = None, msg: str | None = None) -> int:
    if msg is None:
        msg = (
            f"integer in [{minimum}, {maximum}]" if (minimum is not None and maximum is not None)
            else (f"integer >= {minimum}" if minimum is not None else "integer")
        )
    if _is_bool_like(val):
        raise ValueError(f"{flag} {val!r}: {msg}")
    try:
        ival = operator.index(val)
    except TypeError as exc:
        raise ValueError(f"{flag} {val!r}: {msg}") from exc
    if (minimum is not None and ival < minimum) or (maximum is not None and ival > maximum):
        raise ValueError(f"{flag} {val!r}: {msg}")
    return int(ival)


def _parse_float(val: Any, flag: str, lo: float | None = None, hi: float | None = None, *, lo_strict: bool = False) -> float:
    if lo is not None and hi is not None and math.isfinite(hi):
        msg = f"finite float in {'(' if lo_strict else '['}{lo}, {hi}]"
    elif lo is not None:
        msg = f"finite float {'>' if lo_strict else '>='} {lo}"
    else:
        msg = "finite float"
    if _is_bool_like(val):
        raise ValueError(f"{flag} {val!r}: {msg}")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{flag} {val!r}: {msg}") from exc
    if not math.isfinite(fval) or (lo is not None and (fval <= lo if lo_strict else fval < lo)) or (hi is not None and fval > hi):
        raise ValueError(f"{flag} {val!r}: {msg}")
    return fval


def _validate_option_value(spec: OptionSpec, val: Any, *, kaggle_mode: bool, resolve_paths: bool = True) -> Any:
    flag = spec.eff_kaggle_flag if kaggle_mode else spec.key
    default = spec.eff_notebook_default if kaggle_mode else spec.default

    if val is None:
        if spec.kind == "choice" and default is not None:
            raise ValueError(f"{flag} {val!r}: one of {spec.choices}")
        if spec.kind in ("int", "float") and default is not None and (kaggle_mode or spec.default is not None):
            raise ValueError(f"{flag} {val!r}: None is not allowed")
        if spec.kind == "bool" and default is not None:
            raise ValueError(f"{flag} {val!r}: boolean required")
        return None
    if spec.kind == "choice":
        assert spec.choices is not None
        if val not in spec.choices:
            raise ValueError(f"{flag} {val!r}: one of {spec.choices}")
        return val
    if spec.kind == "bool":
        if not _is_bool_like(val):
            raise ValueError(f"{flag} {val!r}: boolean required")
        return bool(val)
    if spec.kind == "bool_opt":
        if not _is_bool_like(val):
            raise ValueError(f"{flag} {val!r}: boolean or None")
        return bool(val)
    if spec.kind == "int":
        min_v = spec.kaggle_min_val if (kaggle_mode and spec.kaggle_min_val is not None) else spec.min_val
        max_v = int(spec.max_val) if spec.max_val is not None else None
        msg = "integer >= 100 (notebook uses default top=100)" if (kaggle_mode and spec.key == "top_high_mw") else None
        return _parse_int(val, flag, int(min_v) if min_v is not None else None, max_v, msg=msg)
    if spec.kind == "float":
        return _parse_float(
            val, flag,
            float(spec.min_val) if spec.min_val is not None else None,
            float(spec.max_val) if spec.max_val is not None else None,
            lo_strict=spec.min_strict,
        )
    if spec.kind == "path":
        if spec.key == "flare_cache" and _is_bool_like(val):
            if bool(val):
                raise ValueError(f"{flag} {val!r}: expected directory path, False/'off'/'none', or None")
            return "off"
        return resolve_asset_path(val, flag=flag, kaggle_mode=kaggle_mode, resolve_paths=resolve_paths, is_kaggle_asset=spec.kaggle_filename)
    if spec.kind == "path_list":
        raw_items = [p.strip() for p in str(val).split(",") if p.strip()] if isinstance(val, (str, Path)) else ([str(x).strip() for x in val if str(x).strip()] if isinstance(val, (list, tuple)) else None)
        if raw_items is None: raise ValueError(f"{flag} {val!r}: expected list of paths or None")
        if not raw_items: return None if spec.default is None else []
        return [resolve_asset_path(x, flag=flag, kaggle_mode=kaggle_mode, resolve_paths=resolve_paths, is_kaggle_asset=True) for x in raw_items] if spec.kaggle_filename else raw_items
    if spec.kind == "str":
        if isinstance(val, Path):
            return str(val)
        if not isinstance(val, str):
            raise ValueError(f"{flag} {val!r}: expected string or None")
        return val
    raise ValueError(f"unsupported option kind {spec.kind!r} for {spec.key}")
# --------------------------------------------------------------------------------------------- --set KEY=VALUE parsing
def parse_set_override(expr: str, *, kaggle_mode: bool = False) -> tuple[str, Any]:
    """Parse one `--set KEY=VALUE` expression strictly against `OPTION_SPECS`.

    Accepts canonical `OPTION_SPECS` keys and Kaggle stack-key aliases (`glacier_pos`, `glacier_neg`,
    `flare`, `flare_v2`, `iceberg`). Raises `ValueError` on missing `=`, unknown keys, or invalid literals.
    """
    if not isinstance(expr, str) or "=" not in expr:
        raise ValueError(f"--set {expr!r}: expected KEY=VALUE")
    raw_key, raw_val = expr.split("=", 1)
    key = raw_key.strip()
    spec = SPEC_BY_KEY.get(key) or SPEC_BY_STACK_KEY.get(key)
    if spec is None:
        raise ValueError(f"--set {expr!r}: unknown pipeline config option {key!r}")
    if kaggle_mode and spec.notebook_const is None and spec.key != "weights":
        raise ValueError(f"--set {expr!r}: option {key!r} is not a Kaggle notebook stack option")

    text = raw_val.strip()
    low = text.lower()
    if spec.key == "flare_cache":
        if low in ("off", "none", "false", "0"):
            return spec.key, "off"
        if low in ("true", "1", "yes", "on"):
            raise ValueError(f"--set {expr!r}: flare_cache cannot be {raw_val!r} (pass a directory path, 'off'/'none', or 'null')")
    if low in ("none", "null"):
        return spec.key, None
    if spec.kind in ("bool", "bool_opt"):
        if low in ("true", "1", "yes", "on"):
            return spec.key, True
        if low in ("false", "0", "no", "off"):
            return spec.key, False
        raise ValueError(f"--set {expr!r}: expected boolean (true/false/1/0)")
    if spec.kind == "int":
        try:
            if low in ("true", "false"):
                raise ValueError
            return spec.key, int(text)
        except ValueError as exc:
            raise ValueError(f"--set {expr!r}: expected integer for {spec.key}") from exc
    if spec.kind == "float":
        try:
            if low in ("true", "false"):
                raise ValueError
            fval = float(text)
        except ValueError as exc:
            raise ValueError(f"--set {expr!r}: expected finite float for {spec.key}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"--set {expr!r}: expected finite float for {spec.key}")
        return spec.key, fval
    if spec.kind == "path_list":
        if not text:
            return spec.key, []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except Exception as exc:
                raise ValueError(f"--set {expr!r}: invalid JSON list for {spec.key}: {exc}") from exc
            if not isinstance(parsed, list):
                raise ValueError(f"--set {expr!r}: expected list of paths for {spec.key}")
            return spec.key, [str(x) for x in parsed]
        return spec.key, [p.strip() for p in text.split(",") if p.strip()]
    return spec.key, raw_val


def parse_set_overrides(items: list[str] | tuple[str, ...] | None, *, kaggle_mode: bool = False) -> dict[str, Any]:
    """Parse a sequence of `--set KEY=VALUE` strings into canonical `{key: typed_value}` (later entries win)."""
    return dict(parse_set_override(expr, kaggle_mode=kaggle_mode) for expr in items or ())


# --------------------------------------------------------------------------------------------- PipelineConfig dataclass


@dataclass(frozen=True)
class PipelineConfig:
    """Typed, validated, declarative configuration for all pipeline stages and Kaggle deployment."""

    # ranker
    weights: str | None = None; adduct_weights: str | None = None; pooling: str | None = None
    centring: str | None = None; ranker_combine: str | None = None; ranker_instrument_override: str | None = None
    # formula & formula_rank
    ppm: float | None = None; timstof_ppm_offset: float = 0.0; formula_rank_mode: str = "legacy"
    chance_window: float | None = None; density_prior: float | None = None
    ppm_penalty_free: float | None = None; ppm_penalty_slope: float | None = None; ppm_penalty_cap: float | None = None
    # formula_to_isomer
    top_high_mw: int | None = None; high_mw_threshold: float = 500.0
    # glacier
    glacier_pos_checkpoint: str | None = None; glacier_pos_simulations: list[str] | None = None
    glacier_pos_instrument: str = "timsTOF"; glacier_pos_cache: str | None = None; glacier_pos_mode: str = "mh"
    glacier_neg_checkpoint: str | None = None; glacier_neg_simulations: list[str] | None = None
    glacier_neg_instrument: str = "timsTOF"; glacier_neg_cache: str | None = None; glacier_neg_mode: str = "mh35"
    glacier_neg_null_energy: str = "35ev"; glacier_energy_match: bool = False; glacier_null_energy: str = "35ev"
    glacier_merge_mode: str = "bpi"; glacier_metric: str = "cosine"; glacier_metric_scope: str = "all"
    glacier_entropy_weight: float = 0.5; glacier_batch_size: int | None = None; glacier_ion_loss_mode: str = "legacy"
    # flare
    flare_checkpoint: str | None = None; flare_weight: float = 0.50; flare_scale: float = 1.7380; flare_renorm: float = 1.1110
    flare_mode: str = "combined"; flare_adduct_weights: str | None = None
    flare_v2_checkpoint: str | None = None; flare_v2_weight: float = 0.50; flare_v2_scale: float = 1.0
    flare_v2_adduct_weights: str | None = None; flare_strip_stereo: bool = False; flare_instrument_override: str | None = None
    flare_scores: str | None = None; flare_v2_scores: str | None = None; flare_cache: str | bool | None = None
    # iceberg
    iceberg_checkpoint: str | None = None; iceberg_mode: str = "ensemble"; iceberg_weight: float = 0.35
    iceberg_scale: float = 1.0; iceberg_instrument: str = "timsTOF"; iceberg_metric: str = "hybrid"
    iceberg_entropy_weight: float = 0.5; iceberg_energy_match: bool = False; iceberg_null_energy: str = "35ev"
    iceberg_max_nodes: int = 100; iceberg_simulations: list[str] | None = None
    iceberg_cache: str | None = None; iceberg_scores: str | None = None
    # combiner & forensic
    spectral_combiner_v2: str | None = None; aprior_model: str | None = None; aprior_weight: float | None = None
    listnet_model: str | None = None; meta_reranker: str | None = None
    loss_weight_floor: float | None = None; fragment_rules_v2: bool = False
    # library
    library_mode: str = "legacy"; library_metric: str = "entropy"; library_cross_adduct: bool = True
    library_min_matched: int = 2; library_cutoff: float | None = None; library_light_cutoff: float | None = None
    library_light_precursor_mz: float = 350.0; library_polarity_blend: float = 1.0; library_min_linear_cosine: float = 0.0
    library_tie_band: float = 0.0; library_promotion_guard: str | None = None; lib_weight: float = 25.0; lib_floor: float = 0.45; multi_adduct_bonus: float = 2.0
    e180_exclude_keys: str | None = None; e180_library_policy: str | None = None
    e180_high_gate_cutoff: float = 0.90; e180_high_gate_min_matched: int = 4
    # shortlist
    npflag_before_shortlist: bool | None = None; npobt_before_shortlist: bool | None = None
    npflag_shortlist_scale: float | None = None; shortlist_size: int | None = None
    shortlist_adaptive_threshold: int | None = None; shortlist_large_size: int | None = None
    shortlist_annotated_quota: int | None = None; shortlist_strategy: str | None = None
    shortlist_pubchem: int | None = None; shortlist_max_annotated: int | None = None
    shortlist_zero_prior_probe: bool = False
    # Track 1C batch molecular networking, Track 2A grounded virtual NPs, & Track 3.5 unified deep reach
    batch_delta_net: bool = False; virtual_np_kmax: int = 0; virtual_np_min_place: int = 4
    virtual_np_min_admit_modcos: float = 0.65; virtual_np_sp_slot_margin: float = 1.0
    virtual_np_min_sp_vs_known_top: float = -2.0; virtual_np_modcos_tier_weight: float = 6.0
    deep_reach: bool = False; deep_reach_kmax: int = 2; deep_reach_min_place: int = 4
    deep_reach_min_vnp1_modcos: float = 0.65; deep_reach_min_vnp2_modcos: float = 0.68
    deep_reach_vnp1_sp_margin: float = -2.0; deep_reach_vnp2_sp_margin: float = -1.0
    deep_reach_regio_sp_margin: float = 1.5; deep_reach_sp_slot_margin: float = 1.0
    deep_reach_stage1_mode: str = "ens4"; deep_reach_vnp1_cap: int = 4; deep_reach_vnp2_cap: int = 2
    deep_reach_regio_cap: int = 2; deep_reach_glyco_recomb: bool = False; deep_reach_mmp_edit: bool = False
    deep_reach_mmp_lib: str | None = None; deep_reach_specialist_dir: str | None = None
    deep_reach_specialist_prob_threshold: float = 0.12; deep_reach_regio_slot_margin: float = 2.5
    deep_reach_specialist_tier3_prob: float | None = None; deep_reach_specialist_tier3_margin: float | None = None
    deep_reach_specialist_tier2_prob: float | None = None; deep_reach_specialist_tier2_margin: float | None = None
    deep_reach_specialist_tier1_prob: float | None = None; deep_reach_specialist_tier1_margin: float | None = None
    deep_reach_tail_kmax: int | None = None; deep_reach_tail_prob_threshold: float | None = None
    deep_reach_tail_min_place: int | None = None; deep_reach_tail_slot_margin: float | None = None
    deep_reach_shift_specialist_dir: str | None = None; deep_reach_shift_blend_weight: float | None = None
    deep_reach_multicond_specialist_dir: str | None = None; deep_reach_bayes_allocator_file: str | None = None
    deep_reach_predicted_parent_store: str | None = None; deep_reach_predicted_parent_min_modcos: float = 0.60
    deep_reach_predicted_parent_k: int = 20; deep_reach_predicted_parent_min_place: int = 4
    deep_reach_predicted_parent_metric: str = "modcos"; deep_reach_predicted_parent_max_parents: int = 12
    deep_reach_formula_rescue: bool = False; deep_reach_formula_rescue_min_modcos: float = 0.68
    deep_reach_formula_rescue_cap: int = 16; deep_reach_formula_rescue_min_place: int = 4; reach_exclude_e180_parents: bool = False; reach_novel_formula_rescue: bool = False; reach_novel_formula_min_mass: float = 400.0; reach_novel_formula_min_modcos: float = 0.65; reach_novel_formula_max_formulas: int = 2; extra_reference_parquet: str | None = None
    subformula_ranker_file: str | None = None; w13c1_extra_checkpoints: list[str] | None = None; subformula_ranker_weight: float = 0.0; subformula_ranker_h1_frac: float = 0.25; w13c1_use_per_candidate_formula: bool = False; w13c1_infer_missing_adduct: bool = False; w13c1_cond_weight_mode: str = "uniform"; w13c1_weight: float | None = None; w13c1_weight_pubchem: float | None = None
    extlib_gapfill_parquet: str | None = None; extlib_gapfill_cutoff: float = 0.82; extlib_gapfill_min_matched: int = 4; anacross_checkpoints: list[str] | None = None; anacross_ref_structs: str | None = None; anacross_ref_meta: str | None = None; anacross_weight: float = 0.0; anacross_blend_mode: str = "raw"; c3_placer_config: str | None = None; dreams_ana_config: str | None = None; dreams_ana_weight: float = 0.0; multispec_pool_mode: str = "linear"; idf_modcos_tables: str | None = None; idf_modcos_weight: float = 0.0; idf_modcos_mode: str = "armC_sqrt_mz"; fiora_v2_checkpoint: str | None = None; fiora_v2_weight: float = 0.0; fiora_v2_metric: str = "entropy"; fiora_v2_max_spectra: int = 16; fiora_g3_checkpoint: str | None = None; fiora_g3_weight: float = 0.0; extra_forward_spec: str | None = None; mass_vnp_dir: str | None = None; mass_vnp_mode: str | None = None
    # metadata (never forwarded to stages or notebook constants)
    profile_name: str | None = None

    def validate(self, *, kaggle_mode: bool = False, weights_block: dict | None = None, resolve_paths: bool = True) -> PipelineConfig:
        """Validate all field values, types, ranges, safe filenames, and cross-option compatibility."""
        norm: dict[str, Any] = {}
        active: dict[str, Any] = {}
        for spec in OPTION_SPECS:
            val = _validate_option_value(spec, getattr(self, spec.key), kaggle_mode=kaggle_mode, resolve_paths=resolve_paths)
            norm[spec.key] = val
            ref_default = spec.eff_notebook_default if kaggle_mode else spec.default
            if value_changed(val, ref_default):
                active[spec.key] = val

        # GLACIER routing rules
        has_pos = (norm["glacier_pos_checkpoint"] is not None) or bool(norm["glacier_pos_simulations"])
        has_neg = (norm["glacier_neg_checkpoint"] is not None) or bool(norm["glacier_neg_simulations"])
        if any(k in active for k in ("glacier_neg_mode", "glacier_neg_instrument", "glacier_neg_null_energy")) or norm["glacier_neg_cache"] is not None:
            if not has_neg:
                raise ValueError("--glacier-neg-mode, --glacier-neg-instrument, --glacier-neg-null-energy, and --glacier-neg-cache require --glacier-neg")
        if "glacier_neg_null_energy" in active and norm["glacier_neg_mode"] != "adduct_energy":
            raise ValueError("--glacier-neg-null-energy requires --glacier-neg-mode adduct_energy")
        if ("glacier_pos_instrument" in active or "glacier_pos_mode" in active) and not has_pos:
            raise ValueError("--glacier-pos-instrument and --glacier-pos-mode require --glacier-pos")
        if "glacier_null_energy" in active and not bool(norm["glacier_energy_match"]):
            if not (has_neg and norm["glacier_neg_mode"] == "adduct_energy" and norm["glacier_neg_null_energy"] in ("inherit", "match")):
                raise ValueError("--glacier-null-energy requires --glacier-energy-match")
        uses_energy_plan = bool(norm["glacier_energy_match"]) or norm["glacier_pos_mode"] == "adduct_energy" or (has_neg and norm["glacier_neg_mode"] == "adduct_energy")
        if "glacier_merge_mode" in active and not uses_energy_plan:
            raise ValueError("--glacier-merge-mode requires --glacier-energy-match, --glacier-pos-mode adduct_energy, or --glacier-neg-mode adduct_energy")
        if "glacier_entropy_weight" in active and norm["glacier_metric"] != "hybrid":
            raise ValueError("--glacier-entropy-weight requires --glacier-metric hybrid")
        if "glacier_metric_scope" in active and norm["glacier_metric"] == "cosine":
            raise ValueError("--glacier-metric-scope requires --glacier-metric entropy or hybrid")

        # Library & e180 rules
        lib_mode = norm["library_mode"]
        lib_non_legacy = [k for k in ("library_metric", "library_cross_adduct", "library_min_matched", "library_polarity_blend", "library_min_linear_cosine") if k in active]
        if lib_non_legacy and lib_mode not in ("fragment_max", "continuous"):
            raise ValueError(f"{lib_non_legacy} require --library-mode fragment_max or continuous")
        if (norm["library_cutoff"] is not None or norm["library_light_cutoff"] is not None) and lib_mode == "continuous":
            raise ValueError("--library-cutoff/--library-light-cutoff cannot be combined with --library-mode continuous")
        if "library_light_precursor_mz" in active and norm["library_light_cutoff"] is None:
            raise ValueError("--library-light-precursor-mz requires --library-light-cutoff")
        if "library_tie_band" in active and lib_mode != "fragment_max": raise ValueError("--library-tie-band requires --library-mode fragment_max")
        if norm["library_promotion_guard"] not in (None, "none"):
            if lib_mode != "fragment_max": raise ValueError("--library-promotion-guard requires --library-mode fragment_max")
            if norm["listnet_model"] is not None: raise ValueError("--library-promotion-guard cannot be combined with --listnet-model")
        lib_cont = [k for k in ("lib_weight", "lib_floor", "multi_adduct_bonus") if k in active]
        if lib_cont and lib_mode != "continuous": raise ValueError(f"{lib_cont} require --library-mode continuous")
        if norm["e180_library_policy"] in ("exclude", "high_gate") and norm["e180_exclude_keys"] is None: raise ValueError(f"--e180-library-policy {norm['e180_library_policy']} requires --e180-exclude-keys")
        if norm["e180_library_policy"] == "high_gate" and lib_mode == "legacy" and norm["listnet_model"] is None: raise ValueError("--e180-library-policy high_gate requires --library-mode fragment_max or continuous")
        extlib_extra = [k for k in ("extlib_gapfill_cutoff", "extlib_gapfill_min_matched") if k in active]
        if extlib_extra and norm["extlib_gapfill_parquet"] is None: raise ValueError(f"{extlib_extra} require --extlib-gapfill-parquet")
        if norm["extlib_gapfill_parquet"] is not None and lib_mode != "fragment_max": raise ValueError("--extlib-gapfill-parquet requires --library-mode fragment_max")

        # Shortlist & formula/isomer rules
        if (norm["shortlist_adaptive_threshold"] is not None) != (norm["shortlist_large_size"] is not None):
            raise ValueError("--shortlist-adaptive-threshold and --shortlist-large-size must be passed together")
        if norm["shortlist_large_size"] is not None:
            base_sl = int(norm["shortlist_size"] or (weights_block.get("shortlist") if weights_block else 100) or 100)
            if int(norm["shortlist_large_size"]) < base_sl:
                raise ValueError(f"--shortlist-large-size ({norm['shortlist_large_size']}) must be >= shortlist size ({base_sl})")
        if norm["npflag_shortlist_scale"] is not None and norm["npflag_before_shortlist"] is not True and norm["npobt_before_shortlist"] is not True:
            raise ValueError("--npflag-shortlist-scale requires --npflag-before-shortlist or --npobt-before-shortlist")
        if "high_mw_threshold" in active and norm["top_high_mw"] is None:
            raise ValueError("--high-mw-threshold requires --top-high-mw")

        # FLARE, ICEBERG, APRIOR, combiner_v2, meta_reranker, ListNet rules
        use_fl1 = (norm["flare_checkpoint"] is not None) or (norm["flare_scores"] is not None)
        use_fl2 = (norm["flare_v2_checkpoint"] is not None) or (norm["flare_v2_scores"] is not None)
        if norm["flare_checkpoint"] is not None and norm["flare_scores"] is not None:
            raise ValueError("pass either flare_checkpoint or flare_scores, not both")
        if norm["flare_v2_checkpoint"] is not None and norm["flare_v2_scores"] is not None:
            raise ValueError("pass either flare_v2_checkpoint or flare_v2_scores, not both")
        flare_extra = [k for k in ("flare_weight", "flare_scale", "flare_renorm", "flare_mode", "flare_adduct_weights", "flare_strip_stereo", "flare_instrument_override") if k in active]
        if flare_extra and not (use_fl1 or use_fl2):
            raise ValueError(f"{flare_extra} require --flare or --flare-v2")
        flare_v2_extra = [k for k in ("flare_v2_weight", "flare_v2_scale", "flare_v2_adduct_weights") if k in active]
        if flare_v2_extra and not use_fl2:
            raise ValueError(f"{flare_v2_extra} require --flare-v2")

        use_ice = (norm["iceberg_checkpoint"] is not None) or (norm["iceberg_scores"] is not None)
        if norm["iceberg_checkpoint"] is not None and norm["iceberg_scores"] is not None:
            raise ValueError("pass either iceberg_checkpoint or iceberg_scores, not both")
        iceberg_extra = [k for k in ("iceberg_mode", "iceberg_weight", "iceberg_scale", "iceberg_instrument", "iceberg_metric", "iceberg_entropy_weight", "iceberg_energy_match", "iceberg_null_energy", "iceberg_max_nodes", "iceberg_simulations", "iceberg_cache") if k in active]
        if iceberg_extra and not use_ice:
            raise ValueError(f"{iceberg_extra} require --iceberg")
        if "iceberg_null_energy" in active and not bool(norm["iceberg_energy_match"]):
            raise ValueError("--iceberg-null-energy requires --iceberg-energy-match")

        if norm["aprior_weight"] is not None and norm["aprior_model"] is None:
            if not (norm["spectral_combiner_v2"] is not None and float(norm["aprior_weight"]) == 0.0):
                raise ValueError("--aprior-weight requires --aprior-model (except --aprior-weight 0 override with --spectral-combiner-v2)")
        if float(norm["subformula_ranker_weight"]) > 0.0 and norm["subformula_ranker_file"] is None:
            raise ValueError("subformula_ranker_weight > 0 requires subformula_ranker_file")
        if "subformula_ranker_h1_frac" in active and norm["subformula_ranker_file"] is None:
            raise ValueError("subformula_ranker_h1_frac requires subformula_ranker_file")
        w13c1_extra = [k for k in ("w13c1_extra_checkpoints", "w13c1_use_per_candidate_formula", "w13c1_infer_missing_adduct", "w13c1_cond_weight_mode", "w13c1_weight", "w13c1_weight_pubchem") if k in active]
        if w13c1_extra and norm["subformula_ranker_file"] is None:
            raise ValueError(f"{w13c1_extra} require subformula_ranker_file")
        if float(norm["anacross_weight"]) > 0.0 and (not norm["anacross_checkpoints"] or norm["anacross_ref_structs"] is None):
            raise ValueError("anacross_weight > 0 requires anacross_checkpoints and anacross_ref_structs")
        if [k for k in ("anacross_ref_structs", "anacross_ref_meta", "anacross_blend_mode") if k in active] and not norm["anacross_checkpoints"]:
            raise ValueError("anacross_ref_structs / anacross_ref_meta / anacross_blend_mode require anacross_checkpoints")
        if float(norm["dreams_ana_weight"]) > 0.0 and norm["dreams_ana_config"] is None: raise ValueError("dreams_ana_weight > 0 requires dreams_ana_config")
        if (float(norm["idf_modcos_weight"]) > 0.0 or "idf_modcos_mode" in active) and norm["idf_modcos_tables"] is None: raise ValueError("idf_modcos_weight > 0 / idf_modcos_mode require idf_modcos_tables")
        if float(norm["fiora_v2_weight"]) > 0.0 and (norm["fiora_v2_checkpoint"] is None or norm["spectral_combiner_v2"] is None): raise ValueError("fiora_v2_weight > 0 requires fiora_v2_checkpoint and spectral_combiner_v2")
        if [k for k in ("fiora_v2_metric", "fiora_v2_max_spectra") if k in active] and norm["fiora_v2_checkpoint"] is None: raise ValueError("fiora_v2_metric / fiora_v2_max_spectra require fiora_v2_checkpoint")
        if float(norm["fiora_g3_weight"]) > 0.0 and (norm["fiora_g3_checkpoint"] is None or norm["spectral_combiner_v2"] is None): raise ValueError("fiora_g3_weight > 0 requires fiora_g3_checkpoint and spectral_combiner_v2")
        if norm["extra_forward_spec"] is not None and (norm["spectral_combiner_v2"] is None or (norm["fiora_g3_checkpoint"] is not None and float(norm["fiora_g3_weight"]) > 0.0)): raise ValueError("extra_forward_spec requires spectral_combiner_v2 and cannot be combined with fiora_g3_weight > 0")
        if norm["mass_vnp_mode"] is not None and norm["mass_vnp_dir"] is None: raise ValueError("mass_vnp_mode requires mass_vnp_dir")
        if norm["w13c1_cond_weight_mode"] != "uniform" and norm["w13c1_weight_pubchem"] is None:
            raise ValueError(f"w13c1_cond_weight_mode={norm['w13c1_cond_weight_mode']!r} requires w13c1_weight_pubchem")
        if norm["w13c1_weight_pubchem"] is not None and norm["w13c1_cond_weight_mode"] == "uniform":
            raise ValueError("w13c1_weight_pubchem requires w13c1_cond_weight_mode != 'uniform'")
        if norm["aprior_model"] is not None and norm["spectral_combiner_v2"] is None:
            if norm["aprior_weight"] is None or float(norm["aprior_weight"]) <= 0.0:
                raise ValueError("--aprior-model without --spectral-combiner-v2 requires --aprior-weight > 0")
        if norm["meta_reranker"] is not None and norm["listnet_model"] is not None:
            raise ValueError("--meta-reranker cannot be combined with --listnet-model")
        if norm["meta_reranker"] is not None and lib_mode == "continuous":
            raise ValueError("--meta-reranker cannot be combined with --library-mode continuous")
        if norm["listnet_model"] is not None:
            if use_fl1 or use_fl2:
                raise ValueError("--flare / --flare-v2 cannot be combined with --listnet-model")
            if norm["spectral_combiner_v2"] is not None:
                raise ValueError("--spectral-combiner-v2 cannot be combined with --listnet-model")
            if norm["aprior_model"] is not None:
                raise ValueError("--aprior-model cannot be combined with --listnet-model")
            if use_ice:
                raise ValueError("--iceberg cannot be combined with --listnet-model")

        # Track 2A grounded virtual NPs & Track 3.5 unified deep reach rules (mutually exclusive)
        vnp_kmax = int(norm["virtual_np_kmax"])
        vnp_extra = [k for k in ("virtual_np_min_place", "virtual_np_min_admit_modcos", "virtual_np_sp_slot_margin", "virtual_np_min_sp_vs_known_top", "virtual_np_modcos_tier_weight") if k in active]
        if vnp_extra and vnp_kmax == 0:
            raise ValueError(f"{vnp_extra} require --virtual-np-kmax > 0")
        if vnp_kmax > 0 and int(norm["virtual_np_min_place"]) < 3:
            raise ValueError(f"--virtual-np-min-place must be >= 3 when active (got {norm['virtual_np_min_place']})")
        use_dr = bool(norm["deep_reach"])
        dr_extra = [k for k in ("deep_reach_kmax", "deep_reach_min_place", "deep_reach_min_vnp1_modcos", "deep_reach_min_vnp2_modcos", "deep_reach_vnp1_sp_margin", "deep_reach_vnp2_sp_margin", "deep_reach_regio_sp_margin", "deep_reach_sp_slot_margin", "deep_reach_stage1_mode", "deep_reach_vnp1_cap", "deep_reach_vnp2_cap", "deep_reach_regio_cap", "deep_reach_glyco_recomb", "deep_reach_mmp_edit", "deep_reach_mmp_lib", "deep_reach_specialist_dir", "deep_reach_specialist_prob_threshold", "deep_reach_regio_slot_margin", "deep_reach_specialist_tier3_prob", "deep_reach_specialist_tier3_margin", "deep_reach_specialist_tier2_prob", "deep_reach_specialist_tier2_margin", "deep_reach_specialist_tier1_prob", "deep_reach_specialist_tier1_margin", "deep_reach_tail_kmax", "deep_reach_tail_prob_threshold", "deep_reach_tail_min_place", "deep_reach_tail_slot_margin", "deep_reach_multicond_specialist_dir", "deep_reach_bayes_allocator_file", "reach_exclude_e180_parents", "reach_novel_formula_rescue", "reach_novel_formula_min_mass", "reach_novel_formula_min_modcos", "reach_novel_formula_max_formulas") if k in active]
        if dr_extra and not use_dr:
            raise ValueError(f"{dr_extra} require --deep-reach")
        nf_extra = [k for k in ("reach_novel_formula_min_mass", "reach_novel_formula_min_modcos", "reach_novel_formula_max_formulas") if k in active]
        if nf_extra and not bool(norm["reach_novel_formula_rescue"]):
            raise ValueError(f"{nf_extra} require --reach-novel-formula-rescue")
        if use_dr and vnp_kmax > 0:
            raise ValueError("deep_reach=True and virtual_np_kmax > 0 are mutually exclusive (deep_reach already includes Track 2A vnp_1step)")
        if use_dr and int(norm["deep_reach_min_place"]) < 3:
            raise ValueError(f"--deep-reach-min-place must be >= 3 when active (got {norm['deep_reach_min_place']})")
        t3p, t2p, t1p = norm["deep_reach_specialist_tier3_prob"], norm["deep_reach_specialist_tier2_prob"], norm["deep_reach_specialist_tier1_prob"]
        if any(k.startswith("deep_reach_specialist_tier") for k in active) and (norm["deep_reach_specialist_dir"] is None or ("deep_reach_specialist_tier3_margin" in active and t3p is None) or ("deep_reach_specialist_tier2_margin" in active and t2p is None) or ("deep_reach_specialist_tier1_margin" in active and t1p is None) or (t3p is not None and t2p is not None and float(t2p) < float(t3p)) or (t2p is not None and t1p is not None and float(t1p) < float(t2p))):
            raise ValueError("the deep_reach_specialist_tier* options require --deep-reach-specialist-dir, each margin requires its probability, tier2_prob must be >= tier3_prob, and tier1_prob >= tier2_prob")
        tail_extra = [k for k in ("deep_reach_tail_prob_threshold", "deep_reach_tail_min_place", "deep_reach_tail_slot_margin") if k in active]
        if (tail_extra or "deep_reach_tail_kmax" in active) and norm["deep_reach_specialist_dir"] is None:
            raise ValueError("deep_reach_tail_* options require --deep-reach-specialist-dir")
        if tail_extra and norm["deep_reach_tail_kmax"] is None:
            raise ValueError(f"{tail_extra} require --deep-reach-tail-kmax")
        if ("deep_reach_shift_specialist_dir" in active or "deep_reach_shift_blend_weight" in active) and (norm["deep_reach_specialist_dir"] is None or norm["deep_reach_shift_specialist_dir"] is None):
            raise ValueError("deep_reach_shift_* options require both --deep-reach-specialist-dir and --deep-reach-shift-specialist-dir")

        # Weight-set compatibility checks (when weights_block is provided)
        if weights_block is not None:
            wname = weights_block.get("name")
            active_stack_keys = {SPEC_BY_KEY[k].eff_stack_key for k in active if SPEC_BY_KEY[k].notebook_const is not None}
            if any(k in _GLACIER_STACK_KEYS for k in active_stack_keys) and not weights_block.get("c"):
                raise ValueError(f"routed GLACIER options require a weight set with GLACIER's term (got {wname!r})")
            if use_ice and (not weights_block.get("c") or weights_block.get("listnet")):
                raise ValueError(f"--iceberg requires a non-ListNet weight set with GLACIER's term c > 0 (got {wname!r})")
            if (use_fl1 or use_fl2) and (not weights_block.get("b") or weights_block.get("listnet")):
                raise ValueError(f"--flare / --flare-v2 requires a non-ListNet weight set with the ranker's cosine term (got {wname!r})")
            if norm["spectral_combiner_v2"] is not None and (not weights_block.get("b") or not weights_block.get("shortlist") or weights_block.get("listnet")):
                raise ValueError(f"--spectral-combiner-v2 requires a non-ListNet shortlist weight set with the ranker's cosine term (got {wname!r})")
            if norm["aprior_model"] is not None and weights_block.get("listnet"):
                raise ValueError(f"--aprior-model cannot be combined with a ListNet weight set (got {wname!r})")
            if any(k in active for k in ("shortlist_size", "shortlist_adaptive_threshold", "shortlist_large_size", "shortlist_annotated_quota", "shortlist_zero_prior_probe")) and not weights_block.get("shortlist"):
                raise ValueError(f"shortlist size/quota/probe options require a weight set with a shortlist scorer (got {wname!r})")
            if "npflag_before_shortlist" in active and not (weights_block.get("npflag") or weights_block.get("npobt")):
                raise ValueError(f"--npflag-before-shortlist requires a weight set with npflag/npobt (got {wname!r})")
            if "npobt_before_shortlist" in active and (not weights_block.get("npobt") or not weights_block.get("shortlist")):
                raise ValueError(f"--npobt-before-shortlist requires a shortlist weight set with npobt (got {wname!r})")
            if norm["meta_reranker"] is not None and (not weights_block.get("b") or not weights_block.get("shortlist") or weights_block.get("listnet")):
                raise ValueError(f"--meta-reranker requires a non-ListNet shortlist weight set with the ranker cosine term (got {wname!r})")
            if "fragment_rules_v2" in active and not (weights_block.get("f") or weights_block.get("l")):
                raise ValueError(f"--fragment-rules-v2 requires a weight set with fragment or neutral-loss terms (got {wname!r})")
            if "loss_weight_floor" in active and not weights_block.get("l"):
                raise ValueError(f"--loss-weight-floor requires a weight set with a neutral-loss weight l (got {wname!r})")
            if "ranker_combine" in active:
                if not weights_block.get("b"):
                    raise ValueError(f"--ranker-combine requires a weight set with the ranker cosine term (got {wname!r})")
                if active["ranker_combine"] != "mean" and len(weights_block.get("ranker_files") or ()) <= 1:
                    raise ValueError(f"--ranker-combine {active['ranker_combine']} requires a multi-checkpoint ranker weight set (got {wname!r})")
            if "ranker_instrument_override" in active and not weights_block.get("b"):
                raise ValueError(f"--ranker-instrument-override requires a weight set with the ranker cosine term (got {wname!r})")

        return replace(self, **norm)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        profile_name: str | None = None,
        kaggle_mode: bool = False,
        weights_block: dict | None = None,
        resolve_paths: bool = True,
        allow_stack_keys: bool = False,
    ) -> PipelineConfig:
        """Construct and validate a `PipelineConfig` from a dict (profile `options` or flat dict)."""
        if not isinstance(data, dict):
            raise ValueError(f"expected JSON object/dict for pipeline config, got {type(data).__name__}")
        mapped: dict[str, Any] = {}
        unknown: list[str] = []
        for k, v in data.items():
            if k in SPEC_BY_KEY:
                mapped[k] = v
            elif allow_stack_keys and k in SPEC_BY_STACK_KEY:
                mapped[SPEC_BY_STACK_KEY[k].key] = v
            else:
                unknown.append(k)
        if unknown:
            raise ValueError(f"unknown pipeline config option(s): {sorted(unknown)}")
        if kaggle_mode:
            for spec in OPTION_SPECS:
                if spec.notebook_default is not _UNSET and spec.key not in mapped:
                    mapped[spec.key] = spec.eff_notebook_default
        return cls(profile_name=profile_name, **mapped).validate(
            kaggle_mode=kaggle_mode, weights_block=weights_block, resolve_paths=resolve_paths,
        )

    @classmethod
    def from_profile(
        cls,
        name_or_path: str | Path,
        *,
        kaggle_mode: bool = False,
        weights_block: dict | None = None,
        resolve_paths: bool = True,
    ) -> PipelineConfig:
        """Load a declarative profile from `pipeline/profiles/<name>.json` or an explicit JSON file path."""
        path = resolve_profile_path(name_or_path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"{path}: invalid JSON profile: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: profile JSON must be an object")
        if "options" in raw:
            bad_top = sorted(k for k in raw if k not in _PROFILE_META_KEYS)
            if bad_top:
                raise ValueError(f"{path}: unknown top-level profile key(s): {bad_top}")
            sv = raw.get("schema_version")
            if sv is not None and sv != PROFILE_SCHEMA_VERSION:
                raise ValueError(f"{path}: unsupported schema_version {sv!r} (expected {PROFILE_SCHEMA_VERSION!r})")
            opts = raw["options"]
            if not isinstance(opts, dict):
                raise ValueError(f"{path}: 'options' must be a JSON object")
        else:
            opts = {k: v for k, v in raw.items() if k not in _PROFILE_META_KEYS}
        pname = str(raw.get("name") or path.stem)
        return cls.from_dict(opts, profile_name=pname, kaggle_mode=kaggle_mode, weights_block=weights_block, resolve_paths=resolve_paths)

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        kaggle_mode: bool = False,
        weights_block: dict | None = None,
        resolve_paths: bool = True,
    ) -> PipelineConfig:
        """Parse and validate a `PipelineConfig` from a JSON string produced by `to_json()`."""
        raw = json.loads(text)
        if not isinstance(raw, dict):
            raise ValueError("JSON config must decode to an object")
        if "options" in raw:
            bad_top = sorted(k for k in raw if k not in _PROFILE_META_KEYS)
            if bad_top:
                raise ValueError(f"unknown top-level config key(s): {bad_top}")
            return cls.from_dict(raw["options"], profile_name=raw.get("name"), kaggle_mode=kaggle_mode, weights_block=weights_block, resolve_paths=resolve_paths)
        return cls.from_dict(raw, kaggle_mode=kaggle_mode, weights_block=weights_block, resolve_paths=resolve_paths)

    @classmethod
    def from_args(
        cls,
        args: argparse.Namespace,
        *,
        base_profile: str | Path | None = None,
        kaggle_mode: bool = False,
        weights_block: dict | None = None,
        resolve_paths: bool = True,
    ) -> PipelineConfig:
        """Build a `PipelineConfig` from `--profile`, optional `--weights`, and repeatable `--set KEY=VALUE` overrides."""
        prof_ref = base_profile if base_profile is not None else getattr(args, "profile", None)
        if prof_ref is not None:
            base = cls.from_profile(prof_ref, kaggle_mode=kaggle_mode, weights_block=None, resolve_paths=resolve_paths)
        elif kaggle_mode:
            base = cls(**{s.key: s.eff_notebook_default for s in OPTION_SPECS if s.notebook_default is not _UNSET})
        else:
            base = cls()

        overrides: dict[str, Any] = {}
        w_arg = getattr(args, "weights", None)
        if w_arg is not None:
            overrides["weights"] = w_arg
        overrides.update(parse_set_overrides(getattr(args, "set_overrides", None), kaggle_mode=kaggle_mode))
        merged = replace(base, **overrides) if overrides else base
        return merged.validate(kaggle_mode=kaggle_mode, weights_block=weights_block, resolve_paths=resolve_paths)

    def _target_kwargs(self, target: str, *, include_defaults: bool = False) -> dict[str, Any]:
        return {s.key: getattr(self, s.key) for s in OPTION_SPECS if s.stage_target == target and (include_defaults or value_changed(getattr(self, s.key), s.default))}

    def to_formula_kwargs(self) -> dict[str, Any]: return self._target_kwargs("formula")
    def to_formula_rank_kwargs(self) -> dict[str, Any]: return self._target_kwargs("formula_rank")
    def to_isomer_kwargs(self) -> dict[str, Any]: return self._target_kwargs("formula_to_isomer")
    def to_stage_kwargs(self, *, include_defaults: bool = False) -> dict[str, Any]: return self._target_kwargs("isomer_rank", include_defaults=include_defaults)
    def to_run_kwargs(self) -> dict[str, Any]: return {s.key: getattr(self, s.key) for s in OPTION_SPECS if not s.stage_only and value_changed(getattr(self, s.key), s.default)}

    def to_stack_options(self, *, weights_block: dict | None = None) -> dict[str, Any]:
        """Validated non-default Kaggle `stack_options` dict (keyed by `kaggle_upload.STACK_SPECS` keys)."""
        nb_fill = {s.key: s.eff_notebook_default for s in OPTION_SPECS if s.notebook_default is not _UNSET and s.default is None and getattr(self, s.key) is None}
        validated = (replace(self, **nb_fill) if nb_fill else self).validate(kaggle_mode=True, weights_block=weights_block, resolve_paths=False)
        return {s.eff_stack_key: getattr(validated, s.key) for s in OPTION_SPECS if s.notebook_const is not None and value_changed(getattr(validated, s.key), s.eff_notebook_default)}

    def to_dict(self, *, include_defaults: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for s in OPTION_SPECS:
            v = getattr(self, s.key)
            if include_defaults or value_changed(v, s.default):
                out[s.key] = list(v) if isinstance(v, tuple) else v
        return out

    def to_json(self, *, include_defaults: bool = False, indent: int = 2) -> str:
        doc: dict[str, Any] = {"schema_version": PROFILE_SCHEMA_VERSION}
        if self.profile_name:
            doc["name"] = self.profile_name
        doc["options"] = self.to_dict(include_defaults=include_defaults)
        return json.dumps(doc, indent=indent, sort_keys=False) + "\n"


_DC_FIELDS = {f.name for f in fields(PipelineConfig)} - {"profile_name"}
_SPEC_KEYS = {s.key for s in OPTION_SPECS}
assert _DC_FIELDS == _SPEC_KEYS, f"PipelineConfig / OPTION_SPECS mismatch: {_DC_FIELDS ^ _SPEC_KEYS}"


# --------------------------------------------------------------------------------------------- profile discovery


def available_profiles(directory: Path = PROFILES_DIR) -> tuple[str, ...]:
    """Sorted names of shipped JSON profiles under `pipeline/profiles/`."""
    d = Path(directory)
    return tuple(sorted(p.stem for p in d.glob("*.json") if not p.stem.startswith("_"))) if d.is_dir() else ()


def resolve_profile_path(name_or_path: str | Path, directory: Path = PROFILES_DIR) -> Path:
    """Resolve a shipped profile name (`wave_d`) or explicit JSON path to a file path."""
    if isinstance(name_or_path, Path):
        if name_or_path.is_file():
            return name_or_path
        raise FileNotFoundError(f"pipeline profile file not found: {name_or_path}")
    text = str(name_or_path).strip()
    if not text: raise ValueError("profile name/path must not be empty")
    cand = Path(text)
    if cand.is_file(): return cand
    if "/" not in text and "\\" not in text:
        stem = text[:-5] if text.endswith(".json") else text
        shipped = Path(directory) / f"{stem}.json"
        if shipped.is_file(): return shipped
        raise FileNotFoundError(f"no pipeline profile named {text!r}: shipped profiles are {list(available_profiles(directory))}, or pass a .json path")
    raise FileNotFoundError(f"pipeline profile file not found: {text}")


def validate_stack_options(stack_options: dict | None, weights_block: dict | None = None) -> dict[str, Any]:
    """Validate opt-in Kaggle notebook stack options and return only non-default entries."""
    if not stack_options: return {}
    unknown = [k for k in stack_options if k not in SPEC_BY_STACK_KEY]
    if unknown: raise ValueError(f"unknown notebook stack option(s): {unknown}")
    mapped = {SPEC_BY_STACK_KEY[skey].key: val for skey, val in stack_options.items()}
    for spec in OPTION_SPECS:
        if spec.notebook_const is not None and spec.key not in mapped:
            mapped[spec.key] = spec.eff_notebook_default
    validated = PipelineConfig(**mapped).validate(kaggle_mode=True, weights_block=weights_block, resolve_paths=False)
    return {s.eff_stack_key: getattr(validated, s.key) for s in OPTION_SPECS if s.notebook_const is not None and value_changed(getattr(validated, s.key), s.eff_notebook_default)}


def notebook_stack_options(namespace: dict[str, Any], *, one_fn, copy_fn, code_dir: Path | None = None) -> dict[str, Any]:
    """Resolve `notebook.py` module-level stack constants into `submission.run()` kwargs via `OPTION_SPECS`."""
    opts: dict[str, Any] = {}
    for spec in OPTION_SPECS:
        if spec.notebook_const is None or spec.notebook_const not in namespace:
            continue
        val = namespace[spec.notebook_const]
        if spec.notebook_copy_tag is not None:
            if val is None:
                continue
            if spec.key == "listnet_model":
                lm = str(val)
                bundled = (code_dir / "pipeline" / "isomer_rank" / "weight_sets" / lm) if (lm.endswith(".json") and code_dir is not None) else None
                opts[spec.key] = (bundled if (bundled is not None and bundled.is_file()) else copy_fn(one_fn(lm), spec.notebook_copy_tag)) if lm.endswith(".json") else lm
            elif spec.key == "deep_reach_specialist_dir":
                try:
                    opts[spec.key] = copy_fn(one_fn(val), spec.notebook_copy_tag)
                except SystemExit:
                    for fn in ("monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json"):
                        last = copy_fn(src := one_fn(fn), spec.notebook_copy_tag)
                    if (src.parent / "monotone_hgbr.json").is_file():
                        copy_fn(src.parent / "monotone_hgbr.json", spec.notebook_copy_tag)
                    opts[spec.key] = Path(last).parent
            elif spec.key == "deep_reach_shift_specialist_dir":
                try:
                    opts[spec.key] = copy_fn(one_fn(val), spec.notebook_copy_tag)
                except SystemExit:
                    for fn in ("monotone_logistic.json", "monotone_hgbr.json", "specialist.record.json"):
                        last = Path(copy_fn(one_fn(f"shift_{fn}"), spec.notebook_copy_tag))
                        if last.is_file():
                            last.replace(last.with_name(fn))
                    opts[spec.key] = last.parent
            elif spec.key == "deep_reach_multicond_specialist_dir":
                try:
                    opts[spec.key] = copy_fn(one_fn(val), spec.notebook_copy_tag)
                except SystemExit:
                    for fn in ("monotone_logistic.json", "monotone_hgbr.json", "specialist.record.json"):
                        last = Path(copy_fn(one_fn(f"multicond_{fn}"), spec.notebook_copy_tag))
                        if last.is_file():
                            last.replace(last.with_name(fn))
                    opts[spec.key] = last.parent
            elif spec.key == "mass_vnp_dir":
                try: opts[spec.key] = copy_fn(one_fn(val), spec.notebook_copy_tag)
                except SystemExit: opts[spec.key] = Path([copy_fn(q, spec.notebook_copy_tag) for p in (Path(one_fn(fn)) for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json")) for q in ((p, p.parent / "cascades_2step.json") if p.name == "rxn_logodds.json" and (p.parent / "cascades_2step.json").is_file() else (p,))][0]).parent
            elif spec.kind == "path_list":
                if val: opts[spec.key] = [str(copy_fn(one_fn(str(fn)), spec.notebook_copy_tag)) for fn in ([val] if isinstance(val, (str, Path)) else list(val))]
            else:
                opts[spec.key] = copy_fn(one_fn(val), spec.notebook_copy_tag)
        elif value_changed(val, spec.eff_notebook_default):
            opts[spec.key] = val
    return opts


def add_profile_args(ap: argparse.ArgumentParser) -> None:
    """Add `--profile NAME|FILE.json` and repeatable `--set KEY=VALUE` overrides to an ArgumentParser."""
    names = ", ".join(available_profiles())
    ap.add_argument("--profile", default=None, help=f"declarative pipeline profile name ({names}) or path to JSON profile")
    ap.add_argument("--set", dest="set_overrides", action="append", default=None, metavar="KEY=VALUE", help="repeatable typed option override from pipeline/config.py OPTION_SPECS (e.g. --set ppm=15.0 --set fragment_rules_v2=false)")
