"""Unified Virtual-Leaderboard Harness (`boardsim_ac/v1`) for Path A + Path C Targeted Evaluation.

Evaluates full coupled end-to-end pipeline profiles across stratified `20 x 400`-molecule virtual
boards sampled from `timstof_np_expanded` (unseen real Bruker `timsTOF` natural products & analogs):
  - `50% <= 348 Da / 50% > 348 Da` mass split
  - `70% CHO / 30% CHNO+other` element composition
  - 5 realistic board strata matching Kaggle board probes:
      * `Class1_twins`    (20%, 80 mols): In-DB, cross-instrument reference spectra visible (`twins`).
      * `Class2A_coconut` (22%, 88 mols): In-DB, curated NP `COCONUT` flags intact (`noref`).
      * `Class2B_unannot` (20%, 80 mols): In-DB, target curated flags masked (`PubChem-only` prior regime, `noref`).
      * `Class3A_1hop`    (23%, 92 mols): Missing-from-DB `Leave-IK14-Out` (`Tier 3A`, `noref`, `library_match` live).
      * `Class3B_cluster` (15%, 60 mols): Missing-from-DB `Leave-Congener-Cluster-Out` (`Tier 3B`, `T >= 0.72`, `noref`, `library_match` live).

True coupled end-to-end stage order per 400-molecule board:
  1. Pre-shortlist (`K=100` vs `W13-A2` `K=200 + soft npflag/noobt`, applied after Class 2B masking / 3A-3B deletion),
  2. Base spectral + prior scoring (`combiner_v2` on `dev04_cube` channels + exact Class 2B masked `prior(k*)`),
  3. Track 1A `library_match` (`promoted` set LIVE on ALL 5 strata, including Class 3A/3B),
  4. Track 1C `batch_delta_net` across the 400-molecule board (respecting Class 3A/3B exclusions),
  5. Track 2 `deep_reach` (`live` filtered by Class 3A/3B parent exclusion set -> `local_isomer_reranker`
     supporting arbitrary `min_place >= 1` and `tail_kmax <= 6`, respecting live `!promoted`).

HARD CONSTRAINTS:
  - 0-CU local CPU only.
  - STRICT CASMI LOCK: zero reads of `build/evaluation/casmi*` anywhere.
  - Zero imports from `pipeline.results.*` or `legacy-pipeline`.
  - Molecule-cluster paired bootstrap 95% CIs (never double-counting a molecule across boards).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import analogue as ANA
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import shortlist as rank_shortlist
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker import scorer as SR_SCORER

SCHEMA_VERSION = "boardsim_ac/v2"
CUT = 25
BASE_SEED = 20261205
DEFAULT_N_BOARDS = 20
DEFAULT_BOARD_SIZE = 400
DEFAULT_CACHE_DIR = BAD.DEFAULT_CACHE_DIR

STRATA: tuple[str, ...] = (
    "Class1_twins",
    "Class2A_coconut",
    "Class2B_unannot",
    "Class3A_1hop",
    "Class3B_cluster",
)
IN_DB_STRATA: tuple[str, ...] = ("Class1_twins", "Class2A_coconut", "Class2B_unannot")
CLASS3_STRATA: tuple[str, ...] = ("Class3A_1hop", "Class3B_cluster")
IN_DB_FATE_BUCKETS: tuple[str, ...] = (
    "not_in_shortlist",
    "in_shortlist_gt25",
    "rank_4_25",
    "rank_2_3",
    "rank_1",
)
CLASS3_FATE_BUCKETS: tuple[str, ...] = (
    "no_parent_retrieved",
    "parent_retrieved_not_generated",
    "generated_filtered_stage1",
    "stage2_rejected_by_specialist",
    "killed_by_false_promo",
    "placed_4_25",
    "placed_1_3",
)
VALID_ABLATION_MODES: tuple[str, ...] = (
    "none",
    "spectral_only",
    "spectral_only_fixed_shortlist",
    "prior_only",
)
STRATUM_QUOTAS_400: dict[str, int] = {
    "Class1_twins": 80,      # 20%
    "Class2A_coconut": 88,   # 22%
    "Class2B_unannot": 80,   # 20%
    "Class3A_1hop": 92,      # 23%
    "Class3B_cluster": 60,   # 15%
}

# Canonical 5-stratum expected board MRR weight presets (exact order matches `STRATA`, each sums to 1.0).
# - `default`: original `STRATUM_QUOTAS_400` design weights (0.20, 0.22, 0.20, 0.23, 0.15).
# - `m6_joint`: T02 M6 joint solver fit across historical Kaggle LB + probe constraints
#   (0.3398, 0.1807, 0.1147, 0.2208, 0.1440; Class 3 = 0.3648, in-DB = 0.6352).
# - `m6_sub1_calibrated`: updated with Wave 14 Sub #1 (`w14_sub1_probe_c2b`, submission 59413117,
#   `--probe unannotated-db-at-place` public score = 0.053 on `w13c1-p59v2` whose Class 2B boardsim
#   MRR is 0.4012 -> implied `w_C2B = 0.053 / 0.4012 = 0.132104 -> 0.1321`). Preserves M6 Class 3
#   (`0.2208 + 0.1440 = 0.3648`) and in-DB total (`0.6352`), scaling `Class1_twins` and `Class2A_coconut`
#   proportionally from `0.5205` to `0.6352 - 0.1321 = 0.5031`:
#     w_C1  = round(0.3398 * 0.5031 / 0.5205, 4) = 0.3284
#     w_C2A = round(0.1807 * 0.5031 / 0.5205, 4) = 0.1747
#     sum   = 0.3284 + 0.1747 + 0.1321 + 0.2208 + 0.1440 = 1.0000
PRIMARY_BOARD_WEIGHT_PRESET = "m6_sub1_calibrated"
BOARD_WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "default": {
        "Class1_twins": 0.20,
        "Class2A_coconut": 0.22,
        "Class2B_unannot": 0.20,
        "Class3A_1hop": 0.23,
        "Class3B_cluster": 0.15,
    },
    "m6_joint": {
        "Class1_twins": 0.3398,
        "Class2A_coconut": 0.1807,
        "Class2B_unannot": 0.1147,
        "Class3A_1hop": 0.2208,
        "Class3B_cluster": 0.1440,
    },
    "m6_sub1_calibrated": {
        "Class1_twins": 0.3284,
        "Class2A_coconut": 0.1747,
        "Class2B_unannot": 0.1321,
        "Class3A_1hop": 0.2208,
        "Class3B_cluster": 0.1440,
    },
}
BOARD_WEIGHT_PRESET_DERIVATION: dict[str, str] = {
    "default": "Uniform 400-molecule board quota weights (0.20, 0.22, 0.20, 0.23, 0.15).",
    "m6_joint": "T02 M6 joint calibration solver (0.3398, 0.1807, 0.1147, 0.2208, 0.1440; Class 3 = 0.3648).",
    "m6_sub1_calibrated": (
        "M6 joint updated with w14_sub1_probe_c2b (sub 59413117 = 0.053 / 0.4012 -> w_C2B = 0.1321); "
        "Class 3 preserved at 0.3648 (0.2208 + 0.1440) and C1:C2A scaled proportionally from 0.5205 to 0.5031 "
        "(w_C1 = 0.3284, w_C2A = 0.1747, sum = 1.0000)."
    ),
}

REACH_CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
W13C1_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
E180_KEYS_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
PROFILES_DIR = ROOT / "pipeline" / "profiles"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_profile_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    s = str(raw).replace("$INPUTS", str(INPUTS)).replace("$ROOT", str(ROOT))
    p = Path(s)
    BAD.assert_no_casmi([p])
    return p


@dataclass(frozen=True)
class ProfileSpec:
    """Self-contained execution specification for one pipeline profile in `boardsim_ac`."""

    name: str
    description: str = ""
    # Pre-shortlist options (Stage 1)
    shortlist_size: int = 100
    npflag_before_shortlist: bool = True
    npobt_before_shortlist: bool = True
    npflag_shortlist_scale: float = 1.0
    shortlist_annotated_quota: int | None = None
    # Track 1A library matching options (Stage 3)
    library_channel: str = "t1a"  # "s4" | "t1a" | "t1a_v2"
    library_cutoff: float = 0.75
    library_light_cutoff: float | None = None
    library_light_precursor_mz: float = 350.0
    e180_high_gate_cutoff: float = 0.90
    # Track 1C batch delta network (Stage 4)
    batch_delta_net: bool = False
    # Track 2 deep reach + local_isomer_reranker (Stage 5)
    deep_reach: bool = False
    deep_reach_specialist_dir: str | None = None
    deep_reach_shift_specialist_dir: str | None = None
    deep_reach_shift_blend_weight: float = 0.0
    deep_reach_kmax: int = 2
    deep_reach_min_place: int = 4
    deep_reach_prob_threshold: float = 0.12
    deep_reach_sp_slot_margin: float = 1.0
    deep_reach_regio_slot_margin: float | None = 2.5
    deep_reach_tier3_prob: float | None = None
    deep_reach_tier2_prob: float | None = None
    deep_reach_tier2_margin: float = 1.5
    deep_reach_tier1_prob: float | None = None
    deep_reach_tier1_margin: float = 2.5
    deep_reach_tail_kmax: int | None = None
    deep_reach_tail_prob_threshold: float = 0.04
    deep_reach_tail_min_place: int = 8
    deep_reach_tail_slot_margin: float = 0.0
    reach_exclude_e180_parents: bool = False
    # Track 2 #59v2 predicted-parent isolated fallback options
    deep_reach_predicted_parent_store: str | None = None
    deep_reach_predicted_parent_metric: str = "modcos"
    deep_reach_predicted_parent_min_modcos: float = 0.60
    deep_reach_predicted_parent_k: int = 20
    deep_reach_predicted_parent_max_parents: int = 12
    deep_reach_predicted_parent_min_place: int = 4
    # Track 2 #22 formula-rescue isolated fallback options
    deep_reach_formula_rescue: bool = False
    deep_reach_formula_rescue_min_modcos: float = 0.68
    deep_reach_formula_rescue_cap: int = 16
    deep_reach_formula_rescue_min_place: int = 4
    reach_novel_formula_rescue: bool = False
    reach_novel_formula_min_mass: float = 350.0
    reach_novel_formula_min_modcos: float = 0.72
    # W13-C1 Subformula-Ranker + conditional blend hook (0% prior shrinkage, stdR == 1.0)
    subformula_ranker_file: str | None = None
    subformula_ranker_weight: float = 0.0
    subformula_ranker_h1_frac: float = 0.25
    subformula_ranker_conditional_mode: str | None = None  # None | "uniform" | "mol_top1_pubchem"
    subformula_ranker_conditional_weight: float | None = None
    # M9 input-ablation diagnostic mode ("none" | "spectral_only" | "prior_only")
    ablation_mode: str = "none"
    # Unsupported profile knobs detected when loading JSON (e.g. legacy #59 v1 modcos fallback)
    unsupported_knobs: tuple[str, ...] = ()
    # Optional metadata (e.g. historical Kaggle LB score)
    historical_lb: float | None = None

    def build_admission_policy(self) -> LIR.SpecialistAdmissionPolicy:
        """Build `SpecialistAdmissionPolicy` supporting arbitrary `min_place >= 1` and `tail_kmax <= 6`."""
        # Note: LIR.SpecialistAdmissionPolicy validates min_place >= 3 for standard slots and opens
        # place 1 / 2 via tier1_prob / tier2_prob. If a caller specifies deep_reach_min_place in {1, 2}
        # without explicit tier1/tier2 probs, map cleanly into tier1/tier2 while keeping policy valid.
        min_place = int(self.deep_reach_min_place)
        tier1_prob = self.deep_reach_tier1_prob
        tier2_prob = self.deep_reach_tier2_prob
        tier3_prob = self.deep_reach_tier3_prob
        if min_place < 1:
            raise ValueError(f"deep_reach_min_place must be >= 1, got {min_place}")
        if min_place == 1 and tier1_prob is None:
            tier1_prob = float(self.deep_reach_prob_threshold)
            tier2_prob = tier2_prob if tier2_prob is not None else float(self.deep_reach_prob_threshold)
            tier3_prob = tier3_prob if tier3_prob is not None else float(self.deep_reach_prob_threshold)
        elif min_place == 2 and tier2_prob is None:
            tier2_prob = float(self.deep_reach_prob_threshold)
            tier3_prob = tier3_prob if tier3_prob is not None else float(self.deep_reach_prob_threshold)
        base_min_place = max(3, min_place)
        protect_top_m = min(2, base_min_place - 1) if tier1_prob is None else 2

        pol = LIR.SpecialistAdmissionPolicy(
            kmax=int(self.deep_reach_kmax),
            protect_top_m=max(2, protect_top_m),
            min_place=base_min_place,
            protect_library_hits=True,
            prob_threshold_slot1=float(self.deep_reach_prob_threshold),
            prob_threshold_slot2=float(self.deep_reach_prob_threshold),
            min_sp_minus_maxk=-3.0,
            sp_slot_margin=float(self.deep_reach_sp_slot_margin),
            regio_slot_margin=self.deep_reach_regio_slot_margin,
            tier3_prob=tier3_prob,
            tier2_prob=tier2_prob,
            tier2_margin=float(self.deep_reach_tier2_margin),
            tier1_prob=tier1_prob,
            tier1_margin=float(self.deep_reach_tier1_margin),
            tier1_require_multi_parent=True,
            tail_kmax=self.deep_reach_tail_kmax,
            tail_prob_threshold=float(self.deep_reach_tail_prob_threshold),
            tail_min_place=int(self.deep_reach_tail_min_place),
            tail_slot_margin=float(self.deep_reach_tail_slot_margin),
        )
        pol.validate()
        return pol


def profile_spec_from_json(
    profile_name_or_path: str | Path,
    *,
    historical_lb: float | None = None,
) -> ProfileSpec:
    """Load a `ProfileSpec` from `pipeline/profiles/<name>.json` or an explicit JSON path."""
    p = Path(profile_name_or_path)
    if not p.is_file():
        p = PROFILES_DIR / f"{profile_name_or_path}.json"
    if not p.is_file():
        raise FileNotFoundError(f"Profile JSON not found: {profile_name_or_path}")
    BAD.assert_no_casmi([p])
    data = json.loads(p.read_text(encoding="utf-8"))
    opts = data.get("options", {})
    name = str(data.get("name", p.stem))
    desc = str(data.get("description", ""))

    # Determine Track 1A library channel
    min_matched = int(opts.get("library_min_matched", 2))
    light_cut = opts.get("library_light_cutoff")
    if min_matched >= 4:
        lib_ch = "t1a_v2" if light_cut is not None else "t1a"
        lib_cut = float(opts.get("library_cutoff", 0.75))
    else:
        lib_ch = "s4"
        lib_cut = float(opts.get("library_cutoff", 0.70))

    # Detect unsupported #59 / #22 / #51b fallback knobs (no unbiased 0-CU Stage-2 score cache for novel rivals)
    # while supporting W13-C1 (subformula_ranker_* + conditional blend hook) live from dev04 cache.
    p59_metric = str(opts.get("deep_reach_predicted_parent_metric") or "modcos")
    unsupported: list[str] = []
    for k in sorted(opts.keys()):
        if (
            k.startswith("deep_reach_predicted_parent_")
            or k.startswith("deep_reach_formula_rescue")
            or k.startswith("reach_novel_formula_rescue")
        ):
            v = opts[k]
            if v is not None and v is not False:
                unsupported.append(f"{k}={v!r}")

    return ProfileSpec(
        name=name,
        description=desc,
        shortlist_size=int(opts.get("shortlist_size", 100)),
        npflag_before_shortlist=bool(opts.get("npflag_before_shortlist", True)),
        npobt_before_shortlist=bool(opts.get("npobt_before_shortlist", True)),
        npflag_shortlist_scale=float(opts.get("npflag_shortlist_scale", 1.0)),
        shortlist_annotated_quota=opts.get("shortlist_annotated_quota"),
        library_channel=lib_ch,
        library_cutoff=lib_cut,
        library_light_cutoff=float(light_cut) if light_cut is not None else None,
        library_light_precursor_mz=float(opts.get("library_light_precursor_mz", 350.0)),
        e180_high_gate_cutoff=float(opts.get("e180_high_gate_cutoff", 0.90)),
        batch_delta_net=bool(opts.get("batch_delta_net", False)),
        deep_reach=bool(opts.get("deep_reach", False)),
        deep_reach_specialist_dir=opts.get("deep_reach_specialist_dir"),
        deep_reach_shift_specialist_dir=opts.get("deep_reach_shift_specialist_dir"),
        deep_reach_shift_blend_weight=float(opts.get("deep_reach_shift_blend_weight", 0.0)),
        deep_reach_kmax=int(opts.get("deep_reach_kmax", 2)),
        deep_reach_min_place=int(opts.get("deep_reach_min_place", 4)),
        deep_reach_prob_threshold=float(opts.get("deep_reach_specialist_prob_threshold", 0.12)),
        deep_reach_sp_slot_margin=float(opts.get("deep_reach_sp_slot_margin", 1.0)),
        deep_reach_regio_slot_margin=(
            float(opts["deep_reach_regio_slot_margin"])
            if opts.get("deep_reach_regio_slot_margin") is not None
            else None
        ),
        deep_reach_tier3_prob=(
            float(opts["deep_reach_specialist_tier3_prob"])
            if opts.get("deep_reach_specialist_tier3_prob") is not None
            else None
        ),
        deep_reach_tier2_prob=(
            float(opts["deep_reach_specialist_tier2_prob"])
            if opts.get("deep_reach_specialist_tier2_prob") is not None
            else None
        ),
        deep_reach_tier2_margin=float(opts.get("deep_reach_specialist_tier2_margin", 1.5)),
        deep_reach_tier1_prob=(
            float(opts["deep_reach_specialist_tier1_prob"])
            if opts.get("deep_reach_specialist_tier1_prob") is not None
            else None
        ),
        deep_reach_tier1_margin=float(opts.get("deep_reach_specialist_tier1_margin", 2.5)),
        deep_reach_tail_kmax=(
            int(opts["deep_reach_tail_kmax"])
            if opts.get("deep_reach_tail_kmax") is not None
            else None
        ),
        deep_reach_tail_prob_threshold=float(opts.get("deep_reach_tail_prob_threshold", 0.04)),
        deep_reach_tail_min_place=int(opts.get("deep_reach_tail_min_place", 8)),
        deep_reach_tail_slot_margin=float(opts.get("deep_reach_tail_slot_margin", 0.0)),
        reach_exclude_e180_parents=bool(opts.get("reach_exclude_e180_parents", False)),
        deep_reach_predicted_parent_store=opts.get("deep_reach_predicted_parent_store"),
        deep_reach_predicted_parent_metric=p59_metric,
        deep_reach_predicted_parent_min_modcos=float(opts.get("deep_reach_predicted_parent_min_modcos", 0.60)),
        deep_reach_predicted_parent_k=int(opts.get("deep_reach_predicted_parent_k", 20)),
        deep_reach_predicted_parent_max_parents=int(opts.get("deep_reach_predicted_parent_max_parents", 12)),
        deep_reach_predicted_parent_min_place=int(opts.get("deep_reach_predicted_parent_min_place", 4)),
        deep_reach_formula_rescue=bool(opts.get("deep_reach_formula_rescue", False)),
        deep_reach_formula_rescue_min_modcos=float(opts.get("deep_reach_formula_rescue_min_modcos", 0.68)),
        deep_reach_formula_rescue_cap=int(opts.get("deep_reach_formula_rescue_cap", 16)),
        deep_reach_formula_rescue_min_place=int(opts.get("deep_reach_formula_rescue_min_place", 4)),
        reach_novel_formula_rescue=bool(opts.get("reach_novel_formula_rescue", False)),
        reach_novel_formula_min_mass=float(opts.get("reach_novel_formula_min_mass", 350.0)),
        reach_novel_formula_min_modcos=float(opts.get("reach_novel_formula_min_modcos", 0.72)),
        subformula_ranker_file=opts.get("subformula_ranker_file"),
        subformula_ranker_weight=float(opts.get("subformula_ranker_weight", 0.0)),
        subformula_ranker_h1_frac=float(opts.get("subformula_ranker_h1_frac", 0.25)),
        subformula_ranker_conditional_mode=opts.get("subformula_ranker_conditional_mode"),
        subformula_ranker_conditional_weight=(
            float(opts["subformula_ranker_conditional_weight"])
            if opts.get("subformula_ranker_conditional_weight") is not None
            else None
        ),
        ablation_mode=str(opts.get("ablation_mode", "none")),
        unsupported_knobs=tuple(unsupported),
        historical_lb=historical_lb,
    )


def default_calibration_profiles() -> list[ProfileSpec]:
    """Return the 5 historical submitted profiles + W13-A2 diagnostic (no silent no-op #59v2 row)."""
    p_s4 = profile_spec_from_json("wave_d_s4", historical_lb=0.482)
    p_t1a = profile_spec_from_json("wave_d_s4_t1a", historical_lb=0.486)
    p_rv2 = profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v2", historical_lb=0.491)
    p_rv4 = profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", historical_lb=0.492)
    p_tcal = profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal", historical_lb=0.490)
    p_w13a2 = replace(
        p_rv4,
        name="w13_a2_global_K200_half_noobt_on_reach_v4",
        description="W13-A2 diagnostic (K=200, npflag_shortlist_scale=0.5, npobt_before_shortlist=False) stacked on reach_v4_shift_p59_fb",
        shortlist_size=200,
        npflag_shortlist_scale=0.5,
        npobt_before_shortlist=False,
        historical_lb=None,
    )
    return [p_s4, p_t1a, p_rv2, p_rv4, p_tcal, p_w13a2]


# ---------------------------------------------------------------------------
# Stratified 20 x 400-Molecule Virtual Board Sampling
# ---------------------------------------------------------------------------

def sample_virtual_boards(
    manifest_df: pd.DataFrame,
    *,
    n_boards: int = DEFAULT_N_BOARDS,
    board_size: int = DEFAULT_BOARD_SIZE,
    base_seed: int = BASE_SEED,
) -> list[pd.DataFrame]:
    """Deterministically sample `n_boards` stratified `board_size`-molecule virtual boards.

    Each 400-molecule board enforces:
      - `50% <= 348 Da / 50% > 348 Da` (`200` light, `200` heavy)
      - `70% CHO / 30% CHNO+other` (`280` CHO, `120` CHNO+other)
      - Zero duplicate molecules within a single board
      - 5 realistic board strata (`20% Class1_twins`, `22% Class2A_coconut`, `20% Class2B_unannot`,
        `23% Class3A_1hop`, `15% Class3B_cluster`), preferring `in_coconut == True` for `Class2A_coconut`
        and `Class2B_unannot` (so Class 2B masking strips real curated NP annotations!).
    """
    BAD.assert_no_casmi(manifest_df["dataset"].unique().tolist())
    prim = manifest_df[manifest_df["in_primary_pool"] == True].copy().reset_index(drop=True)  # noqa: E712
    if len(prim) < board_size:
        raise ValueError(f"Primary pool has {len(prim)} molecules, need >= {board_size}")

    is_light = prim["is_light_le348"].to_numpy(dtype=bool)
    is_cho = (prim["element_class"].astype(str) == "CHO").to_numpy(dtype=bool)

    idx_l_cho = np.flatnonzero(is_light & is_cho)
    idx_l_oth = np.flatnonzero(is_light & (~is_cho))
    idx_h_cho = np.flatnonzero((~is_light) & is_cho)
    idx_h_oth = np.flatnonzero((~is_light) & (~is_cho))

    # Exact 50% light / 50% heavy AND 70% CHO / 30% non-CHO without replacement:
    # For board_size = 400: 120 light-CHO + 80 light-other + 160 heavy-CHO + 40 heavy-other
    n_light = board_size // 2
    n_heavy = board_size - n_light
    n_cho = int(round(0.70 * board_size))
    n_l_cho = min(len(idx_l_cho), max(0, int(round(0.30 * board_size))))
    n_h_cho = min(len(idx_h_cho), n_cho - n_l_cho)
    # Rebalance if a cell is tiny (e.g. synthetic unit tests)
    if n_l_cho + n_h_cho < n_cho:
        rem = n_cho - (n_l_cho + n_h_cho)
        add_l = min(len(idx_l_cho) - n_l_cho, rem)
        n_l_cho += add_l
        rem -= add_l
        add_h = min(len(idx_h_cho) - n_h_cho, rem)
        n_h_cho += add_h
    n_l_oth = min(len(idx_l_oth), n_light - n_l_cho)
    n_h_oth = min(len(idx_h_oth), n_heavy - n_h_cho)

    # Scale stratum quotas proportionally to board_size
    raw_q = {
        k: int(round(v * (board_size / 400.0))) for k, v in STRATUM_QUOTAS_400.items()
    }
    diff = board_size - sum(raw_q.values())
    raw_q["Class3A_1hop"] += diff

    boards: list[pd.DataFrame] = []
    for b in range(int(n_boards)):
        rng = np.random.default_rng(int(base_seed) + b)
        chosen_parts = [
            rng.choice(idx_l_cho, size=n_l_cho, replace=False) if n_l_cho > 0 else np.empty(0, dtype=np.int64),
            rng.choice(idx_l_oth, size=n_l_oth, replace=False) if n_l_oth > 0 else np.empty(0, dtype=np.int64),
            rng.choice(idx_h_cho, size=n_h_cho, replace=False) if n_h_cho > 0 else np.empty(0, dtype=np.int64),
            rng.choice(idx_h_oth, size=n_h_oth, replace=False) if n_h_oth > 0 else np.empty(0, dtype=np.int64),
        ]
        chosen = np.concatenate(chosen_parts)
        if len(chosen) < board_size:
            rem_pool = np.setdiff1d(np.arange(len(prim)), chosen)
            extra = rng.choice(rem_pool, size=board_size - len(chosen), replace=False)
            chosen = np.concatenate([chosen, extra])
        rng.shuffle(chosen)

        bdf = prim.iloc[chosen].copy().reset_index(drop=True)
        bdf["board_id"] = int(b)
        bdf["draw_seed"] = int(base_seed) + b

        # Assign strata:
        # 1. Class1_twins: prefer molecules that actually have cross-instrument reference spectra (`ans_has_twins`)
        #    so Class 1 genuinely tests library matching on known reference compounds.
        # 2. Class2A_coconut & Class2B_unannot: prefer `in_coconut == True` curated NPs (so Class 2B masking
        #    actually strips real curated DB flags!).
        # 3. Class3A_1hop & Class3B_cluster: remaining board molecules.
        n_b = len(bdf)
        assigned = np.full(n_b, "", dtype=object)

        ic_arr = bdf["in_coconut"].to_numpy(dtype=bool)
        if "ans_has_twins" in bdf.columns:
            tw_arr = bdf["ans_has_twins"].to_numpy(dtype=bool)
        else:
            tw_arr = ic_arr.copy()

        # Priority for Class1_twins: has_twins & in_coconut, then has_twins, then rest
        c1_tier1 = np.flatnonzero(tw_arr & ic_arr)
        c1_tier2 = np.flatnonzero(tw_arr & (~ic_arr))
        c1_tier3 = np.flatnonzero(~tw_arr)
        rng.shuffle(c1_tier1)
        rng.shuffle(c1_tier2)
        rng.shuffle(c1_tier3)
        c1_order = np.concatenate([c1_tier1, c1_tier2, c1_tier3])
        q1 = raw_q["Class1_twins"]
        assigned[c1_order[:q1]] = "Class1_twins"

        # Priority for Class2A_coconut and Class2B_unannot from unassigned: in_coconut first
        unass = np.flatnonzero(assigned == "")
        ic_u = unass[ic_arr[unass]]
        non_ic_u = unass[~ic_arr[unass]]
        rng.shuffle(ic_u)
        rng.shuffle(non_ic_u)
        pref_order = np.concatenate([ic_u, non_ic_u])

        q2a = raw_q["Class2A_coconut"]
        q2b = raw_q["Class2B_unannot"]
        assigned[pref_order[:q2a]] = "Class2A_coconut"
        assigned[pref_order[q2a : q2a + q2b]] = "Class2B_unannot"

        rem_idx = np.flatnonzero(assigned == "")
        rng.shuffle(rem_idx)
        pos = 0
        for st_name in ("Class3A_1hop", "Class3B_cluster"):
            cnt = raw_q[st_name]
            assigned[rem_idx[pos : pos + cnt]] = st_name
            pos += cnt

        assert not (assigned == "").any(), "Unassigned board stratum"
        bdf["stratum"] = assigned
        boards.append(bdf)
    return boards


# ---------------------------------------------------------------------------
# Preloaded Data Context for Fast (< 30s across 20 boards) Coupled Replay
# ---------------------------------------------------------------------------

class BoardSimContext:
    """Preloaded read-only evaluation context for fast coupled replay across 20 virtual boards."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        *,
        cube_dir: Path | None = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        tau_cluster: float = BAD.DEFAULT_TAU_CLUSTER,
        same_murcko_dmw_da: float | None = None,
        load_reach: bool = True,
        load_bdn: bool = True,
        log=print,
    ) -> None:
        t0 = time.time()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tau_cluster = float(tau_cluster)
        self.same_murcko_dmw_da = same_murcko_dmw_da
        self.manifest_df = manifest_df.copy()
        self.prim_df = manifest_df[manifest_df["in_primary_pool"] == True].copy().reset_index(drop=True)  # noqa: E712
        BAD.assert_no_casmi(self.prim_df["dataset"].unique().tolist())

        self.weight_cfg = BAD.load_production_weight_config()
        cdir = DC.resolve_cube_dir(cube_dir)
        _, self.cube_mols, self.cube_base, self.cube_chans = DC.load_cube(
            cdir,
            channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
        )

        # Compute exact wave_d_s4 base scores & combiner offsets per allowed dataset via VNS
        self.known_by_ds: dict[str, dict[str, Any]] = {}
        self.mol_cands: dict[tuple[str, str], pd.DataFrame] = {}
        self.mol_info: dict[tuple[str, str], dict[str, Any]] = {}
        prim_pairs = set(zip(self.prim_df["dataset"].astype(str), self.prim_df["molecule_id"].astype(str)))

        for _, r in self.prim_df.iterrows():
            key_pair = (str(r["dataset"]), str(r["molecule_id"]))
            acc = {k for k in str(r["accepted_keys_csv"] or "").split(",") if k}
            if str(r["primary_key"]):
                acc.add(str(r["primary_key"]))
            cid = str(r["cluster_id"]) if "cluster_id" in self.prim_df.columns and pd.notna(r["cluster_id"]) else f"{r['dataset']}:{r['molecule_id']}"
            self.mol_info[key_pair] = {
                "dataset": str(r["dataset"]),
                "molecule_id": str(r["molecule_id"]),
                "cluster_id": cid,
                "primary_key": str(r["primary_key"]),
                "truth_keys": acc,
                "primary_smiles": str(r["primary_smiles"]),
                "is_light_le348": bool(r["is_light_le348"]),
                "element_class": str(r["element_class"]),
                "in_coconut": bool(r["in_coconut"]),
                "pubchem_only": bool(r["pubchem_only"]),
                "neutral_mass": float(r["neutral_mass"]) if pd.notna(r["neutral_mass"]) else float("nan"),
                "stratum_source": str(r["stratum_source"]),
            }

        from pipeline.isomer_rank import combiner as rank_combiner

        w_ship = rank_combiner.resolve(BAD.DEFAULT_WEIGHT_SET)
        a_w = float(w_ship["a"])
        b_w = float(w_ship["b"])
        mol_meta = self.cube_mols.set_index(self.cube_mols["molecule_id"].astype(str))

        all_cand_keys: set[str] = set()
        for ds in BAD.ALLOWED_DEV_DATASETS:
            BAD.assert_no_casmi([ds])
            kn = VNS.compute_wave_d_s4_known_for_dataset(ds, self.cube_mols, self.cube_base, self.cube_chans, tier="dev04")
            kn["mp"] = {str(m): i for i, m in enumerate(kn["mols"])}
            kn["regimes"] = [str(mol_meta.at[str(m), "regime"]) for m in kn["mols"]]
            self.known_by_ds[ds] = kn

            ds_idx = np.flatnonzero(self.cube_base["dataset"].astype(str).to_numpy() == ds)
            sub = self.cube_base.iloc[ds_idx].reset_index(drop=True)
            rk_arr = self.cube_chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)[ds_idx]
            gl_arr = self.cube_chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)[ds_idx]
            f1_arr = self.cube_chans["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)[ds_idx]
            f2_arr = self.cube_chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[ds_idx]
            ic_arr = self.cube_chans["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)[ds_idx]
            lib_nr_t1a = self.cube_chans["lib_t1a"]["lib_noref_t1a"].to_numpy(dtype=np.float64)[ds_idx]
            lib_tw_t1a = self.cube_chans["lib_t1a"]["lib_twins_t1a"].to_numpy(dtype=np.float64)[ds_idx]
            fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(dtype=np.float64), nan=0.0)
            prior_arr = np.nan_to_num(sub["prior"].to_numpy(dtype=np.float64), nan=0.0)

            df_ds = pd.DataFrame(
                {
                    "molecule_id": sub["molecule_id"].astype(str).to_numpy(),
                    "key": sub["key"].astype(str).to_numpy(),
                    "smiles": sub["smiles"].astype(str).to_numpy(),
                    "formula_key": sub["formula_key"].to_numpy(dtype=np.uint64),
                    "formula_rank": kn["formula_rank"],
                    "formula_llr": fllr,
                    "formula": a_w * fllr,
                    "prior": prior_arr,
                    "in_shortlist": sub["in_shortlist"].to_numpy(dtype=bool),
                    "sp_all": kn["sp_all"],
                    "tot_base": kn["tot_base"],
                    "sp_plus_f": kn["sp_all"] + a_w * fllr,
                    "cos_ens4": rk_arr,
                    "glacier_v2": gl_arr,
                    "flare_v1": f1_arr,
                    "flare_v2": f2_arr,
                    "iceberg_bf": ic_arr,
                    "e180_mask": sub["e180_mask"].to_numpy(dtype=bool),
                    "lib_noref_hg": sub["lib_noref_hg"].to_numpy(dtype=np.float64),
                    "lib_twins_hg": sub["lib_twins_hg"].to_numpy(dtype=np.float64),
                    "lib_noref_t1a": lib_nr_t1a,
                    "lib_twins_t1a": lib_tw_t1a,
                    "b_w_cos": b_w * np.nan_to_num(rk_arr, nan=0.0),
                }
            )
            # Filter to primary pool molecules of this dataset
            ds_mids = {m for d, m in prim_pairs if d == ds}
            df_ds = df_ds[df_ds["molecule_id"].isin(ds_mids)].reset_index(drop=True)
            all_cand_keys.update(df_ds["key"].unique().tolist())
            for mid, grp in df_ds.groupby("molecule_id", sort=False):
                self.mol_cands[(ds, str(mid))] = grp.reset_index(drop=True)

        # Load cached candidate index flags (Component 2B)
        flags_df = BAD.load_or_build_candidate_index_flags(sorted(all_cand_keys), cache_dir=self.cache_dir)
        self.flags_by_key: dict[str, dict[str, Any]] = (
            flags_df.set_index("key").to_dict(orient="index") if not flags_df.empty else {}
        )

        # Load e180 excluded keys (for #51a parent filtering)
        self.e180_keys: frozenset[str] = (
            frozenset(k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in rank_score.load_excluded_keys(E180_KEYS_PATH))
            if E180_KEYS_PATH.is_file()
            else frozenset()
        )

        # Preload Track 2 live pools + stage2_scores (if available)
        self.casmi_files_read: int = 0
        self.w13c1_loaded_rows: int = 0
        self.reach_stage2_smap: dict[tuple[str, str, str], dict[str, float]] = {}  # (ds, mid, key) -> scores
        self.reach_novels: dict[tuple[str, str, str], list[dict[str, Any]]] = {}  # (ds, mode_cond, mid) -> scored list
        self.reach_raw_gen: dict[tuple[str, str, str], list[dict[str, Any]]] = {}  # (ds, mode_cond, mid) -> pre-s2 list
        self.parent_smiles_map: dict[str, str] = {}
        for cdf in self.mol_cands.values():
            for k, smi in zip(cdf["key"].tolist(), cdf["smiles"].tolist()):
                if k not in self.parent_smiles_map and smi:
                    self.parent_smiles_map[k] = smi
        if load_reach and REACH_CACHE_DIR.is_dir():
            self._load_reach_pools(prim_pairs, log=log)
            # Populate 100% of best_parent_key SMILES from index.arrow so Tier 3B never leaks missing parents
            all_parent_keys: set[str] = set()
            for recs in self.reach_novels.values():
                for r in recs:
                    pk = str(r.get("best_parent_key") or "").strip()
                    if pk and pk not in self.parent_smiles_map:
                        all_parent_keys.add(pk)
            for recs in self.reach_raw_gen.values():
                for r in recs:
                    pk = str(r.get("best_parent_key") or "").strip()
                    if pk and pk not in self.parent_smiles_map:
                        all_parent_keys.add(pk)
            if all_parent_keys:
                extra_smis = BAD.load_or_build_key_smiles_map(sorted(all_parent_keys), cache_dir=self.cache_dir)
                self.parent_smiles_map.update(extra_smis)

        # Preload W13-C1 Subformula-Ranker dev04 scores (0 CU read-only cache)
        self._load_w13c1_scores(prim_pairs, log=log)

        # Preload Track 1C spectra for primary pool molecules
        self.spectra_by_mol: dict[tuple[str, str], list[tuple]] = {}
        self.bdn_pair_cache: dict[tuple[tuple[str, str], tuple[str, str]], list[tuple[float, float, int]]] = {}
        if load_bdn:
            self._load_bdn_spectra(prim_pairs, log=log)

        # Lazy caches for RDKit fingerprints, Tier 3B exclusions, loaded specialist models, and prob predictions
        self._fp_cache: dict[str, Any] = {}
        self._murcko_cache: dict[str, tuple[str, float]] = {}
        self._tier3b_excl_cache: dict[tuple[str, str, float, float | None], set[str]] = {}
        self._specialist_cache: dict[str, LIR.LocalIsomerSpecialist] = {}
        self._prob_cache: dict[tuple[Any, ...], np.ndarray] = {}

        log(
            f"[boardsim_ac] Context ready in {time.time() - t0:.1f}s: "
            f"{len(self.mol_cands)} primary mols, {len(self.flags_by_key):,} flag keys, "
            f"{len(self.reach_novels):,} reach pools, {self.w13c1_loaded_rows:,} W13-C1 rows"
        )

    def _load_w13c1_scores(self, prim_pairs: set[tuple[str, str]], *, log=print) -> None:
        """Attach read-only W13-C1 (`h2`, `h1_bce`) scores to `self.mol_cands` (zero CASMI reads)."""
        if not W13C1_SCORES_PATH.is_file():
            for cdf in self.mol_cands.values():
                cdf["w13c1_h2"] = np.nan
                cdf["w13c1_h1_bce"] = np.nan
            return
        BAD.assert_no_casmi([W13C1_SCORES_PATH])
        tbl = pq.read_table(
            W13C1_SCORES_PATH,
            columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
        )
        wdf = tbl.to_pandas()
        wdf = wdf[wdf["dataset"].astype(str).isin(BAD.ALLOWED_DEV_DATASETS)].copy()
        BAD.assert_no_casmi(wdf["dataset"].unique().tolist())
        # Group by (dataset, molecule_id) -> {key: (h2, h1_bce)}
        by_mol: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
        for (ds, mid), grp in wdf.groupby(["dataset", "molecule_id"], sort=False):
            pair = (str(ds), str(mid))
            if pair not in prim_pairs:
                continue
            by_mol[pair] = {
                str(k): (float(h2), float(h1))
                for k, h2, h1 in zip(grp["key"].astype(str), grp["h2"].to_numpy(np.float64), grp["h1_bce"].to_numpy(np.float64))
            }
        n_attached = 0
        for pair, cdf in self.mol_cands.items():
            mp = by_mol.get(pair)
            if not mp:
                cdf["w13c1_h2"] = np.nan
                cdf["w13c1_h1_bce"] = np.nan
                continue
            keys = cdf["key"].astype(str).tolist()
            h2_arr = np.full(len(keys), np.nan, dtype=np.float64)
            h1_arr = np.full(len(keys), np.nan, dtype=np.float64)
            for idx, k in enumerate(keys):
                hit = mp.get(k)
                if hit is not None:
                    h2_arr[idx] = hit[0]
                    h1_arr[idx] = hit[1]
                    n_attached += 1
            cdf["w13c1_h2"] = h2_arr
            cdf["w13c1_h1_bce"] = h1_arr
        self.w13c1_loaded_rows = int(n_attached)

    def _load_reach_pools(self, prim_pairs: set[tuple[str, str]], *, log=print) -> None:
        pools_dir = REACH_CACHE_DIR / "pools"
        for ds in BAD.ALLOWED_DEV_DATASETS:
            s2_path = REACH_CACHE_DIR / f"{ds}_stage2_scores.parquet"
            if not s2_path.is_file():
                continue
            kn = self.known_by_ds[ds]
            mols = kn["mols"]
            mol_to_idx = {str(m): i for i, m in enumerate(mols)}
            s2_df = pq.read_table(s2_path).to_pandas()
            ds_mids = {m for d, m in prim_pairs if d == ds}
            s2_df = s2_df[s2_df["molecule_id"].astype(str).isin(ds_mids)].reset_index(drop=True)
            if s2_df.empty:
                continue

            vmol = s2_df["molecule_id"].astype(str).map(mol_to_idx).to_numpy(dtype=np.int64)
            valid_m = vmol >= 0
            if not valid_m.all():
                s2_df = s2_df.loc[valid_m].reset_index(drop=True)
                vmol = vmol[valid_m]

            rk_v = VNS._map_virtual_ranker_zscore(
                [
                    s2_df["cos_A_ema"].to_numpy(np.float64),
                    s2_df["cos_B_ema"].to_numpy(np.float64),
                    s2_df["cos_sim67"].to_numpy(np.float64),
                    s2_df["cos_final30B"].to_numpy(np.float64),
                ],
                vmol,
                kn["rk_stats"],
            )
            sp_v = VNS._compute_virtual_combiner_sp(
                vmol,
                rk_v,
                s2_df["glacier_v2"].to_numpy(np.float64),
                s2_df["flare_v1"].to_numpy(np.float64),
                s2_df["flare_v2"].to_numpy(np.float64),
                s2_df["iceberg_bf"].to_numpy(np.float64),
                kn["cv2_cfg"],
                kn["comb_offsets"],
            )
            smap: dict[tuple[str, str], dict[str, float]] = {}
            for i, (m, k) in enumerate(zip(s2_df["molecule_id"].astype(str), s2_df["key"].astype(str))):
                rec_s = {
                    "sp_neural": float(sp_v[i]),
                    "ranker_z": float(rk_v[i]),
                    "glacier_v2": float(s2_df["glacier_v2"].iat[i]),
                    "flare_v1": float(s2_df["flare_v1"].iat[i]),
                    "flare_v2": float(s2_df["flare_v2"].iat[i]),
                    "iceberg_bf": float(s2_df["iceberg_bf"].iat[i]),
                }
                smap[(m, k)] = rec_s
                self.reach_stage2_smap[(ds, m, k)] = rec_s

            for mode in ("noref", "twins"):
                p_live = pools_dir / f"{ds}_{mode}_live.parquet"
                if not p_live.is_file():
                    continue
                ldf = pq.read_table(p_live).to_pandas()
                ldf = ldf[ldf["molecule_id"].astype(str).isin(ds_mids)].reset_index(drop=True)
                # Prefer condition == "B" for missing-from-DB and "A" for in-DB; store by (ds, mode, mid, cond)
                for (mid, cond), grp in ldf.groupby(["molecule_id", "condition"], sort=False):
                    raw_recs = grp.to_dict(orient="records")
                    self.reach_raw_gen[(ds, f"{mode}_{cond}", str(mid))] = raw_recs
                    recs: list[dict[str, Any]] = []
                    for r in raw_recs:
                        sc = smap.get((str(mid), str(r["key"])))
                        if sc is None or not math.isfinite(sc["sp_neural"]):
                            continue
                        rc = dict(r)
                        rc.update(sc)
                        recs.append(rc)
                    self.reach_novels[(ds, f"{mode}_{cond}", str(mid))] = recs

    def _load_bdn_spectra(self, prim_pairs: set[tuple[str, str]], *, log=print) -> None:
        for ds in BAD.ALLOWED_DEV_DATASETS:
            sp_path = DC._spectra_parquet_for(ds)
            if not sp_path.is_file():
                continue
            ds_mids = {m for d, m in prim_pairs if d == ds}
            sp_df = pd.read_parquet(
                sp_path,
                columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "precursor_mz"],
            )
            sp_df = sp_df[sp_df["molecule_id"].astype(str).isin(ds_mids)]
            sp_map = ANA.molecule_spectra(sp_df)
            for m in ds_mids:
                self.spectra_by_mol[(ds, m)] = sp_map.get(m, [])

    def get_specialist(self, model_dir: str) -> LIR.LocalIsomerSpecialist:
        p = _resolve_profile_path(model_dir)
        assert p is not None
        key = str(p)
        if key not in self._specialist_cache:
            spec, _, _ = LIR.load_production_specialist(p)
            self._specialist_cache[key] = spec
        return self._specialist_cache[key]

    def get_exclusion_set(
        self,
        ds: str,
        mid: str,
        regime: str,
        *,
        tau_cluster: float | None = None,
        same_murcko_dmw_da: float | None = None,
    ) -> set[str]:
        info = self.mol_info[(ds, mid)]
        tkeys = info["truth_keys"]
        if regime == "tier3a":
            return set(tkeys)
        tau = self.tau_cluster if tau_cluster is None else float(tau_cluster)
        dmw = self.same_murcko_dmw_da if same_murcko_dmw_da is None else float(same_murcko_dmw_da)
        ckey = (ds, mid, tau, dmw)
        if ckey not in self._tier3b_excl_cache:
            cdf = self.mol_cands[(ds, mid)]
            k2s = dict(zip(cdf["key"].tolist(), cdf["smiles"].tolist()))
            # Also include parent keys of live generated candidates so Tier 3B excludes congener parents!
            for mode_c in ("noref_B", "noref_A"):
                for nr in self.reach_novels.get((ds, mode_c, mid), ()):
                    pk = str(nr.get("best_parent_key") or "").strip()
                    if pk and pk not in k2s and pk in self.parent_smiles_map:
                        k2s[pk] = self.parent_smiles_map[pk]
            excl = BAD.compute_congener_exclusions(
                tkeys,
                info["primary_smiles"],
                k2s,
                regime="tier3b",
                tau_cluster=tau,
                same_murcko_dmw_da=dmw,
                fp_cache=self._fp_cache,
                murcko_cache=self._murcko_cache,
            )
            self._tier3b_excl_cache[ckey] = excl
        return self._tier3b_excl_cache[ckey]


# ---------------------------------------------------------------------------
# Coupled End-to-End Board Evaluator
# ---------------------------------------------------------------------------

def _rank_at_k(keys_ranked: Sequence[str], truth_keys: set[str], k: int = CUT) -> int | None:
    for rnk, key in enumerate(keys_ranked[:k], start=1):
        if key in truth_keys:
            return rnk
    return None


def _mrr_at_k(keys_ranked: Sequence[str], truth_keys: set[str], k: int = CUT) -> float:
    rnk = _rank_at_k(keys_ranked, truth_keys, k=k)
    return (1.0 / float(rnk)) if rnk is not None else 0.0


def _classify_in_db_fate(final_keys: Sequence[str], truth_keys: set[str], df_m: pd.DataFrame) -> str:
    rnk = _rank_at_k(final_keys, truth_keys, k=CUT)
    if rnk == 1:
        return "rank_1"
    if rnk is not None and rnk <= 3:
        return "rank_2_3"
    if rnk is not None:
        return "rank_4_25"
    if not df_m.empty:
        in_sl_keys = set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist())
        if truth_keys & in_sl_keys:
            return "in_shortlist_gt25"
    return "not_in_shortlist"


def _classify_class3_fate(
    final_keys: Sequence[str],
    truth_keys: set[str],
    *,
    killed_by_false_promo: bool,
    stage2_scored_keys: set[str],
    raw_surviving_gen_keys: set[str],
    had_surviving_parent: bool,
) -> str:
    rnk = _rank_at_k(final_keys, truth_keys, k=CUT)
    if rnk is not None and rnk <= 3:
        return "placed_1_3"
    if rnk is not None:
        return "placed_4_25"
    if killed_by_false_promo:
        return "killed_by_false_promo"
    if truth_keys & stage2_scored_keys:
        return "stage2_rejected_by_specialist"
    if truth_keys & raw_surviving_gen_keys:
        return "generated_filtered_stage1"
    if had_surviving_parent:
        return "parent_retrieved_not_generated"
    return "no_parent_retrieved"


def _is_key_annotated(key: str, flags_by_key: Mapping[str, Mapping[str, Any]], *, masked_keys: set[str] | None = None) -> bool:
    if masked_keys and key in masked_keys:
        return False
    rec = flags_by_key.get(key)
    if rec is None:
        return False
    return any(bool(rec.get(f, False)) for f in rank_score.ANNOTATION_FLAGS)


def _library_scores_and_cutoff(
    cdf: pd.DataFrame,
    spec: ProfileSpec,
    *,
    is_twins: bool,
    is_light_le348: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(lib_sim, per_row_cutoff)` for one molecule under `spec`."""
    n = len(cdf)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if spec.library_channel == "s4":
        col = "lib_twins_hg" if is_twins else "lib_noref_hg"
    else:
        col = "lib_twins_t1a" if is_twins else "lib_noref_t1a"
    lib = cdf[col].to_numpy(dtype=np.float64)
    base_cut = float(spec.library_cutoff)
    if spec.library_light_cutoff is not None and is_light_le348:
        base_cut = max(base_cut, float(spec.library_light_cutoff))
    e180 = cdf["e180_mask"].to_numpy(dtype=bool)
    cut = np.where(e180, max(base_cut, float(spec.e180_high_gate_cutoff)), base_cut)
    return lib, cut


def _prepare_molecule_stage1_stage2(
    ctx: BoardSimContext,
    ds: str,
    mid: str,
    stratum: str,
    spec: ProfileSpec,
    *,
    tau_cluster: float | None = None,
    same_murcko_dmw_da: float | None = None,
    diag_out: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    """Run Stage 1 (pre-shortlist) & Stage 2 (base spectral + W13-C1 + prior) for one molecule.

    Returns `(scored_cand_df, excluded_keys)`.
    """
    ablation = str(spec.ablation_mode or "none").strip().lower()
    if ablation not in VALID_ABLATION_MODES:
        raise ValueError(f"Unknown ablation_mode {spec.ablation_mode!r}; expected one of {VALID_ABLATION_MODES}")

    raw_df = ctx.mol_cands[(ds, mid)]
    info = ctx.mol_info[(ds, mid)]
    tkeys = info["truth_keys"]
    excluded_keys: set[str] = set()

    if stratum == "Class3A_1hop":
        excluded_keys = ctx.get_exclusion_set(ds, mid, "tier3a")
        df = BAD.filter_candidates_by_exclusion(raw_df, excluded_keys)
    elif stratum == "Class3B_cluster":
        excluded_keys = ctx.get_exclusion_set(
            ds, mid, "tier3b", tau_cluster=tau_cluster, same_murcko_dmw_da=same_murcko_dmw_da
        )
        df = BAD.filter_candidates_by_exclusion(raw_df, excluded_keys)
    else:
        df = raw_df.copy()

    if df.empty:
        return df, excluded_keys

    # Determine whether we need to recompute shortlist / prior (Class 2B OR non-default shortlist config)
    non_default_sl = (
        int(spec.shortlist_size) != 100
        or (not spec.npflag_before_shortlist)
        or (not spec.npobt_before_shortlist)
        or float(spec.npflag_shortlist_scale) < 1.0
        or spec.shortlist_annotated_quota is not None
    )

    if ablation == "spectral_only":
        # M9 spectral-only ablation: prior = 0, shortlist & Stage 2 driven by spectral + formula_llr only
        old_prior = df["prior"].to_numpy(dtype=np.float64)
        f_term = df["formula"].to_numpy(dtype=np.float64)
        b_cos = df["b_w_cos"].to_numpy(dtype=np.float64)
        s1_spec = f_term + b_cos
        mol0 = np.zeros(len(df), dtype=np.int64)
        sl_idx = rank_shortlist.rows(
            mol0,
            s1_spec,
            df["formula_rank"].to_numpy(dtype=np.int64),
            int(spec.shortlist_size),
        )
        new_short = np.zeros(len(df), dtype=bool)
        if len(sl_idx):
            new_short[sl_idx] = True
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df["tot_base"].to_numpy(dtype=np.float64) - old_prior
        dropped_sl = ~new_short
        if dropped_sl.any():
            sp_all[dropped_sl] = b_cos[dropped_sl]
            tot[dropped_sl] = f_term[dropped_sl] + b_cos[dropped_sl]
        df["prior"] = np.zeros(len(df), dtype=np.float64)
        df["in_shortlist"] = new_short
        df["sp_all"] = sp_all
        df["tot_base"] = tot
        df["sp_plus_f"] = sp_all + f_term
    elif stratum == "Class2B_unannot":
        # Component 2B: mask ground-truth curated flags BEFORE pre-shortlist AND in post-shortlist prior(k*)
        new_prior, _, new_short = BAD.exact_full_formula_masked_prior(
            df,
            ctx.flags_by_key,
            cfg=ctx.weight_cfg,
            cosine=df["cos_ens4"].to_numpy(dtype=np.float64),
            formula_llr=df["formula_llr"].to_numpy(dtype=np.float64),
            formula_rank=df["formula_rank"].to_numpy(dtype=np.int64),
            cube_prior=df["prior"].to_numpy(dtype=np.float64),
            mask_truth_keys=tkeys,
            shortlist_size=int(spec.shortlist_size),
            npflag_before_shortlist=bool(spec.npflag_before_shortlist),
            npobt_before_shortlist=bool(spec.npobt_before_shortlist),
            npflag_shortlist_scale=float(spec.npflag_shortlist_scale),
            shortlist_annotated_quota=spec.shortlist_annotated_quota,
        )
        # Update total score: if a candidate drops out of shortlist, it loses shortlisted neural channels
        old_prior = df["prior"].to_numpy(dtype=np.float64)
        tot = df["tot_base"].to_numpy(dtype=np.float64) + (new_prior - old_prior)
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        # Candidates excluded by pre-shortlist fall back to non-shortlist base ranker score
        dropped_sl = ~new_short
        if dropped_sl.any():
            b_cos = df["b_w_cos"].to_numpy(dtype=np.float64)
            f_term = df["formula"].to_numpy(dtype=np.float64)
            tot[dropped_sl] = new_prior[dropped_sl] + f_term[dropped_sl] + b_cos[dropped_sl]
            sp_all[dropped_sl] = b_cos[dropped_sl]
        df["prior"] = new_prior
        df["in_shortlist"] = new_short
        df["tot_base"] = tot
        df["sp_all"] = sp_all
        df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
    elif non_default_sl:
        # Recompute exact full-formula-calibrated shortlist under W13-A2 (post-shortlist prior 100% frozen!)
        _, new_short = BAD.recompute_calibrated_shortlist_for_molecule(
            df,
            ctx.flags_by_key,
            cfg=ctx.weight_cfg,
            cosine=df["cos_ens4"].to_numpy(dtype=np.float64),
            formula_llr=df["formula_llr"].to_numpy(dtype=np.float64),
            formula_rank=df["formula_rank"].to_numpy(dtype=np.int64),
            cube_prior=df["prior"].to_numpy(dtype=np.float64),
            shortlist_size=int(spec.shortlist_size),
            npflag_before_shortlist=bool(spec.npflag_before_shortlist),
            npobt_before_shortlist=bool(spec.npobt_before_shortlist),
            npflag_shortlist_scale=float(spec.npflag_shortlist_scale),
            shortlist_annotated_quota=spec.shortlist_annotated_quota,
        )
        old_sl = df["in_shortlist"].to_numpy(dtype=bool)
        gained_sl = new_short & (~old_sl)
        dropped_sl = old_sl & (~new_short)
        tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
        sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
        changed = False
        if gained_sl.any():
            kn = ctx.known_by_ds[ds]
            mol_idx = kn["mp"].get(mid, -1)
            if mol_idx >= 0:
                g_idx = np.flatnonzero(gained_sl)
                vmol = np.full(len(g_idx), mol_idx, dtype=np.int64)
                sp_g = VNS._compute_virtual_combiner_sp(
                    vmol,
                    df["cos_ens4"].to_numpy(dtype=np.float64)[g_idx],
                    df["glacier_v2"].to_numpy(dtype=np.float64)[g_idx],
                    df["flare_v1"].to_numpy(dtype=np.float64)[g_idx],
                    df["flare_v2"].to_numpy(dtype=np.float64)[g_idx],
                    df["iceberg_bf"].to_numpy(dtype=np.float64)[g_idx],
                    kn["cv2_cfg"],
                    kn["comb_offsets"],
                )
                valid_g = np.isfinite(sp_g)
                if valid_g.any():
                    gi_ok = g_idx[valid_g]
                    sp_all[gi_ok] = sp_g[valid_g]
                    tot[gi_ok] = df["prior"].to_numpy(dtype=np.float64)[gi_ok] + df["formula"].to_numpy(dtype=np.float64)[gi_ok] + sp_g[valid_g]
                    changed = True
        if dropped_sl.any():
            b_cos = df["b_w_cos"].to_numpy(dtype=np.float64)
            f_term = df["formula"].to_numpy(dtype=np.float64)
            pr_arr = df["prior"].to_numpy(dtype=np.float64)
            sp_all[dropped_sl] = b_cos[dropped_sl]
            tot[dropped_sl] = pr_arr[dropped_sl] + f_term[dropped_sl] + b_cos[dropped_sl]
            changed = True
        if changed:
            df["tot_base"] = tot
            df["sp_all"] = sp_all
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        df["in_shortlist"] = new_short

    # W13-C1 Subformula-Ranker + conditional blend hook (0% prior shrinkage, exact stdR == 1.0)
    if ablation != "prior_only" and "w13c1_h2" in df.columns and "w13c1_h1_bce" in df.columns:
        sl_mask = df["in_shortlist"].to_numpy(dtype=bool)
        w_eff = float(spec.subformula_ranker_weight)
        cond_mode = (spec.subformula_ranker_conditional_mode or "").strip().lower()
        if cond_mode == "mol_top1_pubchem" and spec.subformula_ranker_conditional_weight is not None:
            sl_idx = np.flatnonzero(sl_mask)
            if len(sl_idx) > 0:
                tot_sl = df["tot_base"].to_numpy(dtype=np.float64)[sl_idx]
                top1_i = int(sl_idx[int(np.argmax(np.nan_to_num(tot_sl, nan=-1e9)))])
                top1_key = str(df["key"].iat[top1_i])
                masked = tkeys if stratum == "Class2B_unannot" else None
                if not _is_key_annotated(top1_key, ctx.flags_by_key, masked_keys=masked):
                    w_eff = float(spec.subformula_ranker_conditional_weight)
        if w_eff > 0.0:
            if int(sl_mask.sum()) >= 2:
                sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                h2_sl = df["w13c1_h2"].to_numpy(dtype=np.float64)[sl_mask]
                h1_sl = df["w13c1_h1_bce"].to_numpy(dtype=np.float64)[sl_mask]
                if np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any():
                    z_h2_sl = SR_SCORER._zscore_1d(h2_sl)
                    z_h1_sl = SR_SCORER._zscore_1d(h1_sl)
                    mol_z = np.zeros(int(sl_mask.sum()), dtype=np.int64)
                    sp_old_sl = sp_all[sl_mask].copy()
                    sp_new, binfo = SR_SCORER.apply_variance_locked_blend(
                        sp_old_sl,
                        z_h2_sl,
                        z_h1_sl,
                        mol_z,
                        1,
                        weight=w_eff,
                        h1_frac=float(spec.subformula_ranker_h1_frac),
                    )
                    sp_delta = sp_new - sp_old_sl
                    sp_all[sl_mask] = sp_new
                    f_arr = df["formula"].to_numpy(dtype=np.float64)
                    tot_arr_m = df["tot_base"].to_numpy(dtype=np.float64).copy()
                    tot_arr_m[sl_mask] = tot_arr_m[sl_mask] + sp_delta
                    df["sp_all"] = sp_all
                    df["sp_plus_f"] = sp_all + f_arr
                    df["tot_base"] = tot_arr_m
                    if diag_out is not None:
                        err = float(binfo.get("max_abs_std_ratio_err", 0.0))
                        diag_out["w13c1_max_abs_std_ratio_err"] = max(
                            float(diag_out.get("w13c1_max_abs_std_ratio_err", 0.0)), err
                        )

    if ablation == "spectral_only_fixed_shortlist":
        # Unconfounded M9 ablation: exact same masked shortlist + neural scores as full_baseline, only prior = 0
        pr_arr = df["prior"].to_numpy(dtype=np.float64)
        df["tot_base"] = df["tot_base"].to_numpy(dtype=np.float64) - pr_arr
        df["prior"] = np.zeros(len(df), dtype=np.float64)
    elif ablation == "prior_only":
        # M9 prior-only ablation: spectral = 0, ranking driven by prior + formula_llr only
        f_arr = df["formula"].to_numpy(dtype=np.float64)
        pr_arr = df["prior"].to_numpy(dtype=np.float64)
        df["sp_all"] = np.zeros(len(df), dtype=np.float64)
        df["sp_plus_f"] = f_arr.copy()
        df["tot_base"] = pr_arr + f_arr

    return df, excluded_keys


def evaluate_board(
    ctx: BoardSimContext,
    board_df: pd.DataFrame,
    spec: ProfileSpec,
    *,
    tau_cluster: float | None = None,
    same_murcko_dmw_da: float | None = None,
    precomputed_bdn_pairs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run true coupled end-to-end Stages 1 -> 5 on one 400-molecule virtual board."""
    n_mol = len(board_df)
    mol_pairs: list[tuple[str, str]] = [
        (str(d), str(m)) for d, m in zip(board_df["dataset"], board_df["molecule_id"])
    ]
    strata_arr: list[str] = board_df["stratum"].astype(str).tolist()
    cluster_ids: list[str] = [
        str(ctx.mol_info[mp].get("cluster_id", f"{mp[0]}:{mp[1]}")) for mp in mol_pairs
    ]

    # Stages 1 & 2: per-molecule pre-shortlist + base spectral + W13-C1 + prior
    dfs: list[pd.DataFrame] = []
    exclusions: list[set[str]] = []
    lib_list: list[np.ndarray] = []
    cut_list: list[np.ndarray] = []
    stage2_diag: dict[str, Any] = {"w13c1_max_abs_std_ratio_err": 0.0}
    sl_rows_all = 0
    sl_gl_all = 0
    sl_fl2_all = 0
    sl_w13_all = 0
    sl_rows_2b = 0
    sl_gl_2b = 0
    sl_fl2_2b = 0
    sl_w13_2b = 0
    for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
        df_m, excl = _prepare_molecule_stage1_stage2(
            ctx,
            ds,
            mid,
            stratum,
            spec,
            tau_cluster=tau_cluster,
            same_murcko_dmw_da=same_murcko_dmw_da,
            diag_out=stage2_diag,
        )
        dfs.append(df_m)
        exclusions.append(excl)
        if not df_m.empty:
            sl_m = df_m["in_shortlist"].to_numpy(dtype=bool)
            n_sl = int(sl_m.sum())
            if n_sl > 0:
                n_gl = int(np.isfinite(df_m["glacier_v2"].to_numpy(dtype=np.float64)[sl_m]).sum()) if "glacier_v2" in df_m.columns else 0
                n_fl2 = int(np.isfinite(df_m["flare_v2"].to_numpy(dtype=np.float64)[sl_m]).sum()) if "flare_v2" in df_m.columns else 0
                n_w13 = int(np.isfinite(df_m["w13c1_h2"].to_numpy(dtype=np.float64)[sl_m]).sum()) if "w13c1_h2" in df_m.columns else 0
                sl_rows_all += n_sl
                sl_gl_all += n_gl
                sl_fl2_all += n_fl2
                sl_w13_all += n_w13
                if stratum == "Class2B_unannot":
                    sl_rows_2b += n_sl
                    sl_gl_2b += n_gl
                    sl_fl2_2b += n_fl2
                    sl_w13_2b += n_w13
        is_twins = stratum == "Class1_twins"
        is_light = ctx.mol_info[(ds, mid)]["is_light_le348"]
        if str(spec.ablation_mode or "none").strip().lower() == "prior_only":
            lib_m = np.full(len(df_m), np.nan, dtype=np.float64)
            cut_m = np.full(len(df_m), 1.0, dtype=np.float64)
        else:
            lib_m, cut_m = _library_scores_and_cutoff(df_m, spec, is_twins=is_twins, is_light_le348=is_light)
        lib_list.append(lib_m)
        cut_list.append(cut_m)

    # Concatenate board candidates for Stage 3 (Track 1A) & Stage 4 (Track 1C batch_delta_net)
    lens = [len(d) for d in dfs]
    offsets = np.cumsum([0] + lens)
    total_rows = int(offsets[-1])

    if total_rows > 0:
        mol_arr = np.repeat(np.arange(n_mol, dtype=np.int64), lens)
        tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
        frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
        keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
        smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
        fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
        lib_arr = np.concatenate([x for x in lib_list if len(x)])
        cut_arr = np.concatenate([x for x in cut_list if len(x)])
    else:
        mol_arr = np.zeros(0, dtype=np.int64)
        tot_arr = np.zeros(0, dtype=np.float64)
        frank_arr = np.zeros(0, dtype=np.int32)
        keys_arr = np.zeros(0, dtype=object)
        smiles_arr = np.zeros(0, dtype=object)
        fkeys_arr = np.zeros(0, dtype=np.uint64)
        lib_arr = np.zeros(0, dtype=np.float64)
        cut_arr = np.zeros(0, dtype=np.float64)

    # Stage 4: Track 1C batch_delta_net across the 400-molecule board
    ablation_mode = str(spec.ablation_mode or "none").strip().lower()
    if spec.batch_delta_net and ablation_mode != "prior_only" and total_rows > 0 and n_mol >= 2:
        cfg_bdn = BDN.RECOMMENDED_CONFIG
        spectra_list = [ctx.spectra_by_mol.get(mp, []) for mp in mol_pairs]
        board_id = int(board_df["board_id"].iat[0]) if "board_id" in board_df.columns else 0
        bkey = f"board_{board_id}"
        if precomputed_bdn_pairs is not None and bkey in precomputed_bdn_pairs:
            precomp = {"__all__": precomputed_bdn_pairs[bkey]}
        else:
            pairs = BDN.compute_batch_pairs(
                spectra_list,
                sim_mode=cfg_bdn.sim_mode,
                min_matched=cfg_bdn.min_matched,
                window_da=cfg_bdn.window_da,
            )
            if precomputed_bdn_pairs is not None:
                precomputed_bdn_pairs[bkey] = pairs
            precomp = {"__all__": pairs}
        tot_arr, _ = BDN.apply_batch_delta_network(
            mol_arr=mol_arr,
            n_mol=n_mol,
            mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
            tot=tot_arr,
            frank=frank_arr,
            keys=keys_arr,
            smiles=smiles_arr,
            formula_key=fkeys_arr,
            spectra=spectra_list,
            lib_sim=lib_arr,
            lib_cut=cut_arr,
            batch_ids=None,
            config=cfg_bdn,
            precomputed_batch_pairs=precomp,
        )

    # Stage 3 ordering (live library_match promotion on ALL 5 strata) + Stage 5 (Track 2 live deep_reach)
    run_reach = bool(spec.deep_reach and ablation_mode != "prior_only")
    spec_v1 = ctx.get_specialist(spec.deep_reach_specialist_dir) if (run_reach and spec.deep_reach_specialist_dir) else None
    spec_sh = (
        ctx.get_specialist(spec.deep_reach_shift_specialist_dir)
        if (run_reach and spec.deep_reach_shift_specialist_dir and spec.deep_reach_shift_blend_weight > 0.0)
        else None
    )
    policy = spec.build_admission_policy() if run_reach else None

    mrr_out = np.zeros(n_mol, dtype=np.float64)
    promoted_flags = np.zeros(n_mol, dtype=bool)
    fates_out: list[str] = [""] * n_mol
    false_promo_class3 = 0
    false_promo_reach_kills = 0
    tier1_overrides_2b = 0
    tier1_harms_2b = 0

    def _score_novels(
        nov_list: list[dict[str, Any]],
        known_ctx: dict[str, float],
        cache_tag: str,
        ds_k: str,
        mode_k: str,
        cond_k: str,
        mid_k: str,
    ) -> np.ndarray:
        assert spec_v1 is not None
        pkey = (
            cache_tag,
            spec.deep_reach_specialist_dir,
            spec.deep_reach_shift_specialist_dir,
            float(spec.deep_reach_shift_blend_weight),
            bool(spec.reach_exclude_e180_parents),
            ds_k,
            mode_k,
            cond_k,
            mid_k,
            len(nov_list),
            round(known_ctx["max_known_sp"], 4),
            round(known_ctx["top1_known_sp"], 4),
            round(known_ctx["rank2_known_sp"], 4),
            round(known_ctx["rank3_known_sp"], 4),
        )
        pr = ctx._prob_cache.get(pkey)
        if pr is None:
            X1 = LIR.extract_pool_features(nov_list, known_ctx, schema=spec_v1.feature_schema)
            pr = spec_v1.predict_proba(X1)
            if spec_sh is not None:
                Xsh = LIR.extract_pool_features(nov_list, known_ctx, schema=spec_sh.feature_schema)
                w_sh = float(spec.deep_reach_shift_blend_weight)
                pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
            ctx._prob_cache[pkey] = pr
        return pr

    for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
        st, en = int(offsets[i]), int(offsets[i + 1])
        df_m = dfs[i]
        info = ctx.mol_info[(ds, mid)]
        tkeys = info["truth_keys"]
        is_c3 = stratum in CLASS3_STRATA
        if en <= st:
            mrr_out[i] = 0.0
            fates_out[i] = "no_parent_retrieved" if is_c3 else "not_in_shortlist"
            continue

        tot_m = tot_arr[st:en]
        frank_m = frank_arr[st:en]
        lib_m = lib_arr[st:en]
        cut_m = cut_arr[st:en]
        mol0 = np.zeros(en - st, dtype=np.int64)
        perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
        is_promoted = bool(prom.any())
        promoted_flags[i] = is_promoted

        if is_c3 and is_promoted:
            false_promo_class3 += 1

        # Build top-CUT known rows for Stage 5 (Track 2) or final ranking
        top_perm = perm[:CUT]
        keys_m = df_m["key"].to_numpy(dtype=object)[top_perm]
        if not run_reach or spec_v1 is None or policy is None:
            final_keys = [str(k) for k in keys_m.tolist()]
            mrr_out[i] = _mrr_at_k(final_keys, tkeys, k=CUT)
            fates_out[i] = (
                _classify_class3_fate(
                    final_keys,
                    tkeys,
                    killed_by_false_promo=False,
                    stage2_scored_keys=set(),
                    raw_surviving_gen_keys=set(),
                    had_surviving_parent=False,
                )
                if is_c3
                else _classify_in_db_fate(final_keys, tkeys, df_m)
            )
            continue

        # Prepare known_rows dicts for LIR.admit_specialist_candidates
        sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
        f_m = df_m["formula"].to_numpy(dtype=np.float64)
        fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
        prior_m = df_m["prior"].to_numpy(dtype=np.float64)
        known_rows: list[dict[str, Any]] = []
        fk_to_f: dict[int, tuple[float, int]] = {}
        for rnk, idx in enumerate(top_perm, start=1):
            ii = int(idx)
            fki = int(fk_m[ii])
            if fki not in fk_to_f:
                fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
            known_rows.append(
                {
                    "molecule_id": mid,
                    "key": str(df_m["key"].iat[ii]),
                    "rank": rnk,
                    "score": float(tot_m[ii]),
                    "sp_plus_f": float(sp_f_m[ii]),
                    "prior": float(prior_m[ii]),
                    "formula_key": fki,
                    "formula_rank": int(frank_m[ii]),
                    "promoted": bool(prom[ii]),
                    "is_generated": False,
                    "source": "index",
                }
            )
        default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)

        # Build known_ctx for specialist feature extraction
        k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
        k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
        k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
        known_ctx = {
            "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
            "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
            "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
            "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
            **LIR.known_rank_context(k_sp_vals),
        }

        # Fetch Track 2 generated pool: Class 3A/3B use condition B (missing-from-DB), Class 1/2 use condition A
        mode_tag = "twins" if stratum == "Class1_twins" else "noref"
        cond_tag = "B" if is_c3 else "A"
        excl = exclusions[i]
        parent_excl = set(excl)
        if spec.reach_exclude_e180_parents:
            parent_excl |= ctx.e180_keys

        del_ranks: set[int] = set()
        surv_smis: list[str] = []
        if stratum == "Class3B_cluster":
            orig_df = ctx.mol_cands[(ds, mid)]
            orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys)]
            if not orig_b.empty:
                o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                for rnk_1, ok in enumerate(o_keys[:15], start=1):
                    if ok in excl:
                        del_ranks.add(rnk_1)
            surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]

        def _filter_gen(rows_in: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            if not rows_in:
                return []
            if stratum == "Class3B_cluster":
                return BAD.filter_generated_by_parent_exclusion(
                    rows_in,
                    parent_excl,
                    strict_tier3b=True,
                    deleted_seed_ranks=del_ranks,
                    surviving_top_seed_smiles=surv_smis,
                    fp_cache=ctx._fp_cache,
                )
            return BAD.filter_generated_by_parent_exclusion(rows_in, parent_excl)

        raw_live_all = ctx.reach_raw_gen.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
        filt_live_raw = _filter_gen(raw_live_all)
        raw_novs = ctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
        filt_novs = _filter_gen(raw_novs)

        # Track M8 provenance across live Reach + #59v2 + #22
        raw_surviving_gen_keys: set[str] = {str(r["key"]) for r in filt_live_raw}
        stage2_scored_keys: set[str] = set()
        had_surviving_parent = bool(filt_live_raw)

        # Attach exact formula term & sp_plus_f to live generated candidates
        novels: list[dict[str, Any]] = []
        for g in filt_novs:
            f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
            gc = dict(g)
            gc["formula"] = f_val
            gc["formula_rank"] = f_rnk
            gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
            novels.append(gc)
            stage2_scored_keys.add(str(gc["key"]))

        if novels:
            probs = _score_novels(novels, known_ctx, "live", ds, mode_tag, cond_tag, mid)
            merged = LIR.admit_specialist_candidates(known_rows, novels, probs, policy, top_k=CUT)
        else:
            probs = np.zeros(0, dtype=np.float64)
            merged = list(known_rows)

        final_keys = [str(r["key"]) for r in merged]
        mrr_val = _mrr_at_k(final_keys, tkeys, k=CUT)
        mrr_out[i] = mrr_val

        # Track Class 2B Tier-1 Rank-1 overrides & harms (explains reach-v4-tier-cal 0.490 vs 0.492!)
        if stratum == "Class2B_unannot" and merged and bool(merged[0].get("is_generated", False)):
            tier1_overrides_2b += 1
            if known_rows and known_rows[0]["key"] in tkeys and merged[0]["key"] not in tkeys:
                tier1_harms_2b += 1

        # Exact `false_promo_reach_kills` (`Path C x Path A` coupling):
        # On Class 3A/3B with a live false promotion, check whether Track 2 WOULD have rescued k* if !promoted!
        was_killed_by_fp = False
        if is_c3 and is_promoted and mrr_val == 0.0 and novels:
            unprom_known = [{**r, "promoted": False} for r in known_rows]
            merged_cf = LIR.admit_specialist_candidates(unprom_known, novels, probs, policy, top_k=CUT)
            if _mrr_at_k([r["key"] for r in merged_cf], tkeys, k=CUT) > 0.0:
                false_promo_reach_kills += 1
                was_killed_by_fp = True

        fates_out[i] = (
            _classify_class3_fate(
                final_keys,
                tkeys,
                killed_by_false_promo=was_killed_by_fp,
                stage2_scored_keys=stage2_scored_keys,
                raw_surviving_gen_keys=raw_surviving_gen_keys,
                had_surviving_parent=had_surviving_parent,
            )
            if is_c3
            else _classify_in_db_fate(final_keys, tkeys, df_m)
        )

    return {
        "mrr": mrr_out,
        "promoted": promoted_flags,
        "strata": strata_arr,
        "fates": fates_out,
        "mol_keys": [f"{d}:{m}" for d, m in mol_pairs],
        "cluster_ids": cluster_ids,
        "mean_mrr": float(np.mean(mrr_out)) if n_mol else 0.0,
        "false_promo_class3": int(false_promo_class3),
        "false_promo_reach_kills": int(false_promo_reach_kills),
        "tier1_overrides_2b": int(tier1_overrides_2b),
        "tier1_harms_2b": int(tier1_harms_2b),
        "w13c1_max_abs_std_ratio_err": float(stage2_diag["w13c1_max_abs_std_ratio_err"]),
        "sl_counts": {
            "all_rows": int(sl_rows_all),
            "all_glacier": int(sl_gl_all),
            "all_flare2": int(sl_fl2_all),
            "all_w13c1": int(sl_w13_all),
            "c2b_rows": int(sl_rows_2b),
            "c2b_glacier": int(sl_gl_2b),
            "c2b_flare2": int(sl_fl2_2b),
            "c2b_w13c1": int(sl_w13_2b),
        },
    }


# ---------------------------------------------------------------------------
# Molecule-Cluster Paired Bootstrap 95% CIs & Full 20-Board Evaluation
# ---------------------------------------------------------------------------

def molecule_cluster_paired_bootstrap(
    scores_cand: Sequence[float] | np.ndarray,
    scores_base: Sequence[float] | np.ndarray,
    mol_keys: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = BASE_SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI clustered by unique molecule ID (never double-counting across boards).

    Each unique molecule `u` has total weight `w_u` (number of board occurrences) and cluster sum
    `sum_u = sum_{i in u} (cand_i - base_i)`. Resampling unique clusters `u` with replacement
    computes `sum(sum_u*) / sum(w_u*)`, preserving exact cluster correlation without inflating N!
    """
    a = np.asarray(scores_cand, dtype=np.float64)
    b = np.asarray(scores_base, dtype=np.float64)
    if len(a) != len(b) or len(a) != len(mol_keys):
        raise ValueError("scores_cand, scores_base, and mol_keys must have equal length")
    if len(a) == 0:
        return {"mean_cand": 0.0, "mean_base": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_obs": 0, "n_clusters": 0}

    diff = a - b
    # Aggregate by unique molecule cluster
    cluster_map: dict[str, int] = {}
    c_idx = np.empty(len(a), dtype=np.int64)
    for i, mk in enumerate(mol_keys):
        idx = cluster_map.get(mk)
        if idx is None:
            idx = len(cluster_map)
            cluster_map[mk] = idx
        c_idx[i] = idx

    n_c = len(cluster_map)
    w_c = np.bincount(c_idx, minlength=n_c).astype(np.float64)
    d_c = np.bincount(c_idx, weights=diff, minlength=n_c).astype(np.float64)

    point = float(np.sum(d_c) / np.sum(w_c))
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for bi in range(int(n_boot)):
        draw = rng.integers(0, n_c, size=n_c)
        boot[bi] = float(np.sum(d_c[draw]) / np.sum(w_c[draw]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_cand": float(np.mean(a)),
        "mean_base": float(np.mean(b)),
        "delta": point,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_obs": int(len(a)),
        "n_clusters": int(n_c),
    }


def _aggregate_fate_table(
    strata_arr: np.ndarray,
    fates_arr: Sequence[str],
) -> dict[str, Any]:
    """Aggregate M8 per-molecule fate counts and rates by stratum and family."""
    fates = np.asarray(fates_arr, dtype=object)
    by_stratum: dict[str, dict[str, int]] = {}
    by_stratum_rates: dict[str, dict[str, float]] = {}
    in_db_total: dict[str, int] = {b: 0 for b in IN_DB_FATE_BUCKETS}
    class3_total: dict[str, int] = {b: 0 for b in CLASS3_FATE_BUCKETS}

    for st in STRATA:
        mask = strata_arr == st
        n_st = int(mask.sum())
        buckets = CLASS3_FATE_BUCKETS if st in CLASS3_STRATA else IN_DB_FATE_BUCKETS
        counts = {b: int(np.sum(fates[mask] == b)) for b in buckets}
        rates = {b: (float(counts[b]) / float(n_st) if n_st else 0.0) for b in buckets}
        by_stratum[st] = counts
        by_stratum_rates[st] = rates
        target_tot = class3_total if st in CLASS3_STRATA else in_db_total
        for b, c in counts.items():
            target_tot[b] += c

    n_in_db = sum(in_db_total.values())
    n_c3 = sum(class3_total.values())
    return {
        "by_stratum": by_stratum,
        "by_stratum_rates": by_stratum_rates,
        "in_db_total": in_db_total,
        "in_db_rates": {b: (float(c) / float(n_in_db) if n_in_db else 0.0) for b, c in in_db_total.items()},
        "class3_total": class3_total,
        "class3_rates": {b: (float(c) / float(n_c3) if n_c3 else 0.0) for b, c in class3_total.items()},
    }


def evaluate_profile_across_boards(
    ctx: BoardSimContext,
    boards: Sequence[pd.DataFrame],
    spec: ProfileSpec,
    *,
    tau_cluster: float | None = None,
    same_murcko_dmw_da: float | None = None,
    precomputed_bdn_pairs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one `ProfileSpec` across all virtual boards and return full per-board, per-stratum & M8 fate stats."""
    t0 = time.time()
    all_mrr: list[np.ndarray] = []
    all_strata: list[str] = []
    all_fates: list[str] = []
    all_mols: list[str] = []
    all_clusters: list[str] = []
    board_means: list[float] = []
    total_false_promo_c3 = 0
    total_false_promo_kills = 0
    total_t1_ov_2b = 0
    total_t1_harm_2b = 0
    max_w13c1_std_err = 0.0
    sl_tot = {
        "all_rows": 0,
        "all_glacier": 0,
        "all_flare2": 0,
        "all_w13c1": 0,
        "c2b_rows": 0,
        "c2b_glacier": 0,
        "c2b_flare2": 0,
        "c2b_w13c1": 0,
    }

    for bdf in boards:
        res = evaluate_board(
            ctx,
            bdf,
            spec,
            tau_cluster=tau_cluster,
            same_murcko_dmw_da=same_murcko_dmw_da,
            precomputed_bdn_pairs=precomputed_bdn_pairs,
        )
        all_mrr.append(res["mrr"])
        all_strata.extend(res["strata"])
        all_fates.extend(res["fates"])
        all_mols.extend(res["mol_keys"])
        all_clusters.extend(res.get("cluster_ids", res["mol_keys"]))
        board_means.append(res["mean_mrr"])
        total_false_promo_c3 += res["false_promo_class3"]
        total_false_promo_kills += res["false_promo_reach_kills"]
        total_t1_ov_2b += res["tier1_overrides_2b"]
        total_t1_harm_2b += res["tier1_harms_2b"]
        max_w13c1_std_err = max(max_w13c1_std_err, float(res.get("w13c1_max_abs_std_ratio_err", 0.0)))
        sc = res.get("sl_counts") or {}
        for k in sl_tot:
            sl_tot[k] += int(sc.get(k, 0))

    mrr_flat = np.concatenate(all_mrr) if all_mrr else np.zeros(0, dtype=np.float64)
    strata_arr = np.asarray(all_strata, dtype=object)

    per_stratum: dict[str, float] = {}
    for st in STRATA:
        mask = strata_arr == st
        per_stratum[st] = float(np.mean(mrr_flat[mask])) if mask.any() else 0.0

    n_class3 = int(np.sum((strata_arr == "Class3A_1hop") | (strata_arr == "Class3B_cluster")))
    fate_table = _aggregate_fate_table(strata_arr, all_fates)

    def _pct(num: int, den: int) -> float:
        return round(float(num) / float(den), 6) if den else 0.0

    neural_coverage = {
        "all_shortlist_rows": int(sl_tot["all_rows"]),
        "all_glacier_v2_finite_rate": _pct(sl_tot["all_glacier"], sl_tot["all_rows"]),
        "all_flare_v2_finite_rate": _pct(sl_tot["all_flare2"], sl_tot["all_rows"]),
        "all_w13c1_finite_rate": _pct(sl_tot["all_w13c1"], sl_tot["all_rows"]),
        "c2b_shortlist_rows": int(sl_tot["c2b_rows"]),
        "c2b_glacier_v2_finite_rate": _pct(sl_tot["c2b_glacier"], sl_tot["c2b_rows"]),
        "c2b_flare_v2_finite_rate": _pct(sl_tot["c2b_flare2"], sl_tot["c2b_rows"]),
        "c2b_w13c1_finite_rate": _pct(sl_tot["c2b_w13c1"], sl_tot["c2b_rows"]),
    }

    return {
        "profile": spec.name,
        "ablation_mode": str(spec.ablation_mode),
        "historical_lb": spec.historical_lb,
        "unsupported_knobs": list(spec.unsupported_knobs),
        "mean_mrr": float(np.mean(mrr_flat)) if len(mrr_flat) else 0.0,
        "board_std": float(np.std(board_means, ddof=1)) if len(board_means) > 1 else 0.0,
        "board_means": [round(x, 6) for x in board_means],
        "per_stratum": per_stratum,
        "expected_board_mrr_by_preset": compute_expected_board_mrr_point(per_stratum),
        "fate_table": fate_table,
        "neural_coverage": neural_coverage,
        "false_promo_class3": int(total_false_promo_c3),
        "false_promo_class3_rate": float(total_false_promo_c3 / n_class3) if n_class3 else 0.0,
        "false_promo_reach_kills": int(total_false_promo_kills),
        "false_promo_reach_kill_rate": float(total_false_promo_kills / n_class3) if n_class3 else 0.0,
        "tier1_overrides_2b": int(total_t1_ov_2b),
        "tier1_harms_2b": int(total_t1_harm_2b),
        "w13c1_max_abs_std_ratio_err": float(max_w13c1_std_err),
        "casmi_files_read": int(getattr(ctx, "casmi_files_read", 0)),
        "n_boards": len(boards),
        "n_obs": int(len(mrr_flat)),
        "n_unique_molecules": int(len(set(all_mols))),
        "n_unique_clusters": int(len(set(all_clusters))),
        "seconds": round(time.time() - t0, 2),
        "_mrr_flat": mrr_flat,
        "_strata_flat": strata_arr,
        "_fates_flat": all_fates,
        "_mols_flat": all_mols,
        "_clusters_flat": all_clusters,
    }


def compute_expected_board_mrr_point(
    per_stratum: Mapping[str, float],
    weight_presets: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, float]:
    """Compute single-profile weighted expected board MRR across canonical presets from `per_stratum` means."""
    presets = weight_presets or BOARD_WEIGHT_PRESETS
    out: dict[str, float] = {}
    for pname, weights in presets.items():
        w_sum = sum(float(weights[st]) for st in STRATA if st in per_stratum)
        if w_sum <= 0.0:
            out[pname] = 0.0
        else:
            out[pname] = float(
                sum(float(weights[st]) * float(per_stratum[st]) for st in STRATA if st in per_stratum) / w_sum
            )
    return out


def compute_expected_board_mrr(
    cand_res: Mapping[str, Any],
    base_res: Mapping[str, Any],
    *,
    weight_presets: Mapping[str, Mapping[str, float]] | None = None,
    n_boot: int = 2000,
    seed: int = BASE_SEED,
) -> dict[str, Any]:
    """Compute weighted expected board MRR point deltas and congener-cluster paired bootstrap 95% CIs.

    Evaluates all canonical weight presets (`default`, `m6_joint`, `m6_sub1_calibrated`) using the
    exact same congener-cluster resampling unit as `compare_profiles`, preserving cross-stratum
    correlation when a molecule/cluster appears across multiple strata over the 20 virtual boards.
    """
    presets = weight_presets or BOARD_WEIGHT_PRESETS
    for pname, wmap in presets.items():
        missing = [st for st in STRATA if st not in wmap]
        if missing:
            raise ValueError(f"weight preset {pname!r} missing strata {missing}")
        w_tot = sum(float(wmap[st]) for st in STRATA)
        if abs(w_tot - 1.0) > 1e-6:
            raise ValueError(f"weight preset {pname!r} must sum to 1.0, got {w_tot:.8f}")

    m_c = np.asarray(cand_res["_mrr_flat"], dtype=np.float64)
    m_b = np.asarray(base_res["_mrr_flat"], dtype=np.float64)
    clusters = cand_res.get("_clusters_flat", cand_res["_mols_flat"])
    strata = np.asarray(cand_res["_strata_flat"], dtype=object)

    if len(m_c) != len(m_b) or len(m_c) != len(clusters) or len(m_c) != len(strata):
        raise ValueError("cand_res and base_res flat arrays must have matching lengths")

    n_obs = int(len(m_c))
    if n_obs == 0:
        empty_presets = {
            pname: {
                "weights": {st: float(wmap[st]) for st in STRATA},
                "mean_cand": 0.0,
                "mean_base": 0.0,
                "delta": 0.0,
                "ci_lo": 0.0,
                "ci_hi": 0.0,
                "ci_positive": False,
                "n_obs": 0,
                "n_clusters": 0,
                "derivation": BOARD_WEIGHT_PRESET_DERIVATION.get(pname, ""),
            }
            for pname, wmap in presets.items()
        }
        return {
            "schema_version": "expected_board_mrr/v1",
            "primary_preset": PRIMARY_BOARD_WEIGHT_PRESET if PRIMARY_BOARD_WEIGHT_PRESET in presets else next(iter(presets)),
            "bootstrap_group": "cluster_id",
            "presets": empty_presets,
        }

    # Map unique clusters to 0..n_c-1
    cluster_map: dict[str, int] = {}
    c_idx = np.empty(n_obs, dtype=np.int64)
    for i, ck in enumerate(clusters):
        idx = cluster_map.get(ck)
        if idx is None:
            idx = len(cluster_map)
            cluster_map[ck] = idx
        c_idx[i] = idx
    n_c = len(cluster_map)

    n_st = len(STRATA)
    w_cu = np.zeros((n_c, n_st), dtype=np.float64)
    d_cu = np.zeros((n_c, n_st), dtype=np.float64)
    cand_st_means = np.zeros(n_st, dtype=np.float64)
    base_st_means = np.zeros(n_st, dtype=np.float64)
    delta_st_means = np.zeros(n_st, dtype=np.float64)
    st_present = np.zeros(n_st, dtype=bool)
    diff = m_c - m_b

    for s_i, st in enumerate(STRATA):
        mask = strata == st
        if mask.any():
            st_present[s_i] = True
            cand_st_means[s_i] = float(np.mean(m_c[mask]))
            base_st_means[s_i] = float(np.mean(m_b[mask]))
            delta_st_means[s_i] = float(np.mean(diff[mask]))
            w_cu[:, s_i] = np.bincount(c_idx[mask], minlength=n_c).astype(np.float64)
            d_cu[:, s_i] = np.bincount(c_idx[mask], weights=diff[mask], minlength=n_c).astype(np.float64)

    # Pre-sample cluster bootstrap draws once so all presets share identical paired cluster resamples
    rng = np.random.default_rng(int(seed) + 700)
    boot_st_deltas = np.zeros((int(n_boot), n_st), dtype=np.float64)
    boot_st_valid = np.zeros((int(n_boot), n_st), dtype=bool)
    if int(n_boot) > 0:
        for bi in range(int(n_boot)):
            draw = rng.integers(0, n_c, size=n_c)
            den = w_cu[draw].sum(axis=0)
            num = d_cu[draw].sum(axis=0)
            valid = den > 0.0
            boot_st_valid[bi] = valid
            boot_st_deltas[bi, valid] = num[valid] / den[valid]

    presets_out: dict[str, dict[str, Any]] = {}
    for pname, wmap in presets.items():
        w_vec = np.array([float(wmap[st]) for st in STRATA], dtype=np.float64)
        active_w = np.where(st_present, w_vec, 0.0)
        active_w_sum = float(active_w.sum())
        if active_w_sum > 0.0:
            norm_w = active_w / active_w_sum
            mean_cand = float(np.dot(norm_w, cand_st_means))
            mean_base = float(np.dot(norm_w, base_st_means))
            point_delta = float(np.dot(norm_w, delta_st_means))
        else:
            mean_cand = 0.0
            mean_base = 0.0
            point_delta = 0.0

        if int(n_boot) > 0 and active_w_sum > 0.0:
            bw = np.where(boot_st_valid, w_vec[None, :], 0.0)
            bw_sum = bw.sum(axis=1)
            safe_sum = np.where(bw_sum > 0.0, bw_sum, 1.0)
            boot_vals = (bw * boot_st_deltas).sum(axis=1) / safe_sum
            lo, hi = np.percentile(boot_vals, [2.5, 97.5])
            ci_lo, ci_hi = float(lo), float(hi)
        else:
            ci_lo, ci_hi = point_delta, point_delta

        presets_out[pname] = {
            "weights": {st: float(wmap[st]) for st in STRATA},
            "mean_cand": mean_cand,
            "mean_base": mean_base,
            "delta": point_delta,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "ci_positive": bool(ci_lo > 0.0),
            "n_obs": n_obs,
            "n_clusters": int(n_c),
            "derivation": BOARD_WEIGHT_PRESET_DERIVATION.get(pname, ""),
        }

    return {
        "schema_version": "expected_board_mrr/v1",
        "primary_preset": PRIMARY_BOARD_WEIGHT_PRESET if PRIMARY_BOARD_WEIGHT_PRESET in presets_out else next(iter(presets_out)),
        "bootstrap_group": "cluster_id",
        "presets": presets_out,
    }


def compare_profiles(
    cand_res: Mapping[str, Any],
    base_res: Mapping[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = BASE_SEED,
) -> dict[str, Any]:
    """Compute congener-cluster paired bootstrap 95% CIs overall, per stratum, and across expected board MRR presets."""
    m_c = cand_res["_mrr_flat"]
    m_b = base_res["_mrr_flat"]
    clusters = cand_res.get("_clusters_flat", cand_res["_mols_flat"])
    strata = cand_res["_strata_flat"]

    overall = molecule_cluster_paired_bootstrap(m_c, m_b, clusters, n_boot=n_boot, seed=seed)
    by_stratum: dict[str, dict[str, float]] = {}
    for idx, st in enumerate(STRATA):
        mask = strata == st
        if mask.any():
            sub_clusters = [clusters[i] for i in np.flatnonzero(mask)]
            by_stratum[st] = molecule_cluster_paired_bootstrap(
                m_c[mask], m_b[mask], sub_clusters, n_boot=n_boot, seed=seed + 100 + idx
            )
        else:
            by_stratum[st] = {"mean_cand": 0.0, "mean_base": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_obs": 0, "n_clusters": 0}
    expected_board_mrr = compute_expected_board_mrr(cand_res, base_res, n_boot=n_boot, seed=seed)
    return {
        "candidate": cand_res["profile"],
        "baseline": base_res["profile"],
        "bootstrap_group": "cluster_id",
        "overall": overall,
        "by_stratum": by_stratum,
        "expected_board_mrr": expected_board_mrr,
        "delta_false_promo_reach_kills": int(cand_res["false_promo_reach_kills"] - base_res["false_promo_reach_kills"]),
        "delta_tier1_harms_2b": int(cand_res["tier1_harms_2b"] - base_res["tier1_harms_2b"]),
    }


def strip_private_arrays(res: Mapping[str, Any]) -> dict[str, Any]:
    """Return JSON-serializable summary dict without internal numpy arrays."""
    return {k: v for k, v in res.items() if not str(k).startswith("_")}


# ---------------------------------------------------------------------------
# Measurement M9: Input-Ablated Class 2B Baselines (`dev_2_3`)
# ---------------------------------------------------------------------------

def run_m9_class2b_ablations(
    *,
    profile_name: str = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
    split: str = "dev_2_3",
    sealed_confirm_locked: bool = False,
    n_boards: int = DEFAULT_N_BOARDS,
    board_size: int = DEFAULT_BOARD_SIZE,
    base_seed: int = BASE_SEED,
    tau_cluster: float = BAD.DEFAULT_TAU_CLUSTER,
    n_boot: int = 2000,
    out_json: Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Run M9 input-ablated Class 2B diagnostic on `dev_2_3` (full vs fixed-sl spectral_only vs spectral_only vs prior_only)."""
    BAD.validate_split_lock(split, sealed_confirm_locked=sealed_confirm_locked)
    base_spec = profile_spec_from_json(profile_name)
    manifest_full, manifest_meta = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=split, sealed_confirm_locked=sealed_confirm_locked
    )
    boards = sample_virtual_boards(manifest_df, n_boards=n_boards, board_size=board_size, base_seed=base_seed)
    ctx = BoardSimContext(manifest_df, tau_cluster=tau_cluster, log=log)
    bdn_pairs: dict[str, Any] = {}

    specs = [
        ("full_baseline", base_spec),
        (
            "spectral_only_fixed_shortlist",
            replace(base_spec, name=f"{base_spec.name}__spectral_only_fixed_shortlist", ablation_mode="spectral_only_fixed_shortlist"),
        ),
        ("spectral_only", replace(base_spec, name=f"{base_spec.name}__spectral_only", ablation_mode="spectral_only")),
        ("prior_only", replace(base_spec, name=f"{base_spec.name}__prior_only", ablation_mode="prior_only")),
    ]
    raw_res: dict[str, dict[str, Any]] = {}
    for tag, sp in specs:
        log(f"[boardsim_ac M9] Running {tag} ({sp.ablation_mode}) on {split} ({n_boards} x {board_size})...")
        raw_res[tag] = evaluate_profile_across_boards(ctx, boards, sp, precomputed_bdn_pairs=bdn_pairs)
        log(
            f"  -> {tag}: overall={raw_res[tag]['mean_mrr']:.4f}, "
            f"C2B={raw_res[tag]['per_stratum']['Class2B_unannot']:.4f}, "
            f"C2A={raw_res[tag]['per_stratum']['Class2A_coconut']:.4f}"
        )

    c2b_full = raw_res["full_baseline"]["per_stratum"]["Class2B_unannot"]
    c2b_spec_fixed = raw_res["spectral_only_fixed_shortlist"]["per_stratum"]["Class2B_unannot"]
    c2b_spec = raw_res["spectral_only"]["per_stratum"]["Class2B_unannot"]
    c2b_prior = raw_res["prior_only"]["per_stratum"]["Class2B_unannot"]
    diagnosis = {
        "class2b_full_mrr": float(c2b_full),
        "class2b_spectral_only_fixed_shortlist_mrr": float(c2b_spec_fixed),
        "class2b_spectral_only_mrr": float(c2b_spec),
        "class2b_prior_only_mrr": float(c2b_prior),
        "spectral_only_fixed_shortlist_minus_full": float(c2b_spec_fixed - c2b_full),
        "spectral_only_minus_full": float(c2b_spec - c2b_full),
        "full_minus_prior_only": float(c2b_full - c2b_prior),
        "regime_diagnosis": (
            "weight_limited"
            if (c2b_spec_fixed - c2b_full) > 0.05
            else ("representation_limited" if c2b_spec_fixed < 0.50 else "mixed_weight_and_representation")
        ),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "split": split,
        "split_summary": BAD.split_summary(manifest_full),
        "casmi_files_read": int(ctx.casmi_files_read),
        "final_slice_t1_overlap": int(manifest_meta.get("final_slice_t1_overlap", 0)),
        "profile_name": profile_name,
        "unsupported_knobs": list(base_spec.unsupported_knobs),
        "config": {
            "n_boards": int(n_boards),
            "board_size": int(board_size),
            "base_seed": int(base_seed),
            "tau_cluster": float(tau_cluster),
            "n_boot": int(n_boot),
        },
        "arms": {k: strip_private_arrays(v) for k, v in raw_res.items()},
        "comparisons": {
            "spectral_only_fixed_shortlist__vs__full_baseline": compare_profiles(
                raw_res["spectral_only_fixed_shortlist"], raw_res["full_baseline"], n_boot=n_boot, seed=base_seed
            ),
            "spectral_only__vs__full_baseline": compare_profiles(
                raw_res["spectral_only"], raw_res["full_baseline"], n_boot=n_boot, seed=base_seed
            ),
            "prior_only__vs__full_baseline": compare_profiles(
                raw_res["prior_only"], raw_res["full_baseline"], n_boot=n_boot, seed=base_seed
            ),
        },
        "diagnosis": diagnosis,
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Historical Calibration Backtest Runner & CLI
# ---------------------------------------------------------------------------

def run_historical_backtest(
    *,
    split: str = "dev_2_3",
    sealed_confirm_locked: bool = False,
    n_boards: int = DEFAULT_N_BOARDS,
    board_size: int = DEFAULT_BOARD_SIZE,
    base_seed: int = BASE_SEED,
    tau_cluster: float = BAD.DEFAULT_TAU_CLUSTER,
    n_boot: int = 2000,
    out_dir: Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Run the mandatory 0-CU Historical Calibration Backtest across all 5 submitted profiles + W13-A2."""
    BAD.validate_split_lock(split, sealed_confirm_locked=sealed_confirm_locked)
    manifest_full, manifest_meta = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(
        manifest_full, split=split, sealed_confirm_locked=sealed_confirm_locked
    )
    boards = sample_virtual_boards(manifest_df, n_boards=n_boards, board_size=board_size, base_seed=base_seed)
    ctx = BoardSimContext(manifest_df, tau_cluster=tau_cluster, log=log)
    bdn_pairs: dict[str, Any] = {}

    profiles = default_calibration_profiles()
    raw_results: dict[str, dict[str, Any]] = {}
    for spec in profiles:
        if spec.unsupported_knobs:
            log(
                f"  [WARNING] {spec.name}: unsupported #59/#22 knobs not present in 0-CU live cache "
                f"(evaluating live Track 2 pool only): {list(spec.unsupported_knobs)}"
            )
        log(f"[boardsim_ac] Evaluating {spec.name} across {n_boards} x {board_size} boards (split={split})...")
        res = evaluate_profile_across_boards(ctx, boards, spec, precomputed_bdn_pairs=bdn_pairs)
        raw_results[spec.name] = res
        log(
            f"  -> {spec.name}: mean_mrr={res['mean_mrr']:.4f} (LB={spec.historical_lb}), "
            f"C1={res['per_stratum']['Class1_twins']:.4f}, C2A={res['per_stratum']['Class2A_coconut']:.4f}, "
            f"C2B={res['per_stratum']['Class2B_unannot']:.4f}, C3A={res['per_stratum']['Class3A_1hop']:.4f}, "
            f"C3B={res['per_stratum']['Class3B_cluster']:.4f}, "
            f"fp_kills={res['false_promo_reach_kills']}, t1_harms_2b={res['tier1_harms_2b']} ({res['seconds']}s)"
        )

    # Key paired comparisons
    comparisons: dict[str, dict[str, Any]] = {}
    pair_specs = [
        ("wave_d_s4_t1a", "wave_d_s4"),
        ("wave_d_s4_t1a_v2_t1c_reach_v2", "wave_d_s4_t1a"),
        ("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", "wave_d_s4_t1a_v2_t1c_reach_v2"),
        ("wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"),
        ("w13_a2_global_K200_half_noobt_on_reach_v4", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"),
    ]
    for cand_n, base_n in pair_specs:
        if cand_n in raw_results and base_n in raw_results:
            cmp_rec = compare_profiles(
                raw_results[cand_n], raw_results[base_n], n_boot=n_boot, seed=base_seed
            )
            comparisons[f"{cand_n}__vs__{base_n}"] = cmp_rec
            ebm_p = cmp_rec["expected_board_mrr"]["presets"]
            log(
                f"  [expected_board_mrr] {cand_n} vs {base_n}: "
                + ", ".join(
                    f"{pn}={ebm_p[pn]['delta']:+.4f} [{ebm_p[pn]['ci_lo']:+.4f}, {ebm_p[pn]['ci_hi']:+.4f}]"
                    for pn in BOARD_WEIGHT_PRESETS
                    if pn in ebm_p
                )
            )

    # Check success criteria
    s_482 = raw_results["wave_d_s4"]["mean_mrr"]
    s_486 = raw_results["wave_d_s4_t1a"]["mean_mrr"]
    s_491 = raw_results["wave_d_s4_t1a_v2_t1c_reach_v2"]["mean_mrr"]
    s_492 = raw_results["wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"]["mean_mrr"]
    s_490 = raw_results["wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal"]["mean_mrr"]

    checks = {
        "in_realistic_046_053_band": all(0.46 <= x <= 0.53 for x in (s_482, s_486, s_491, s_492, s_490)),
        "monotonic_482_lt_486_lt_491_le_492": bool(s_482 < s_486 < s_491 <= s_492),
        "tier_cal_class2b_delta": float(
            raw_results["wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal"]["per_stratum"]["Class2B_unannot"]
            - raw_results["wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"]["per_stratum"]["Class2B_unannot"]
        ),
        "tier_cal_harms_2b": int(raw_results["wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal"]["tier1_harms_2b"]),
        "reach_v4_false_promo_reach_kills": int(raw_results["wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"]["false_promo_reach_kills"]),
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "split": split,
        "split_summary": BAD.split_summary(manifest_full),
        "casmi_files_read": int(ctx.casmi_files_read),
        "config": {
            "n_boards": int(n_boards),
            "board_size": int(board_size),
            "base_seed": int(base_seed),
            "tau_cluster": float(tau_cluster),
            "n_boot": int(n_boot),
            "stratum_quotas_400": STRATUM_QUOTAS_400,
        },
        "manifest": manifest_meta,
        "profiles": {k: strip_private_arrays(v) for k, v in raw_results.items()},
        "comparisons": comparisons,
        "checks": checks,
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "historical_calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        # Also write clean CSV table
        rows_csv = []
        for k, v in report["profiles"].items():
            row = {
                "profile": k,
                "historical_lb": v["historical_lb"],
                "boardsim_mrr": round(v["mean_mrr"], 6),
                "board_std": round(v["board_std"], 6),
                "false_promo_class3": v["false_promo_class3"],
                "false_promo_reach_kills": v["false_promo_reach_kills"],
                "tier1_overrides_2b": v["tier1_overrides_2b"],
                "tier1_harms_2b": v["tier1_harms_2b"],
            }
            for st in STRATA:
                row[st] = round(v["per_stratum"][st], 6)
            rows_csv.append(row)
        pd.DataFrame(rows_csv).to_csv(out_dir / "historical_calibration.csv", index=False)

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Path A + Path C Targeted Evaluation Suite (boardsim_ac v2)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bt = sub.add_parser("backtest", help="Run mandatory 0-CU historical calibration backtest")
    p_bt.add_argument("--split", choices=BAD.VALID_SPLITS, default="dev_2_3")
    p_bt.add_argument("--sealed-confirm-locked", action="store_true")
    p_bt.add_argument("--n-boards", type=int, default=DEFAULT_N_BOARDS)
    p_bt.add_argument("--board-size", type=int, default=DEFAULT_BOARD_SIZE)
    p_bt.add_argument("--seed", type=int, default=BASE_SEED)
    p_bt.add_argument("--tau-cluster", type=float, default=BAD.DEFAULT_TAU_CLUSTER)
    p_bt.add_argument("--n-boot", type=int, default=2000)
    p_bt.add_argument("--out-dir", type=Path, default=ROOT / "pipeline" / "results" / "eval_boardsim_ac")

    p_ev = sub.add_parser("eval", help="Evaluate a single profile (optionally paired against a baseline)")
    p_ev.add_argument("--profile", required=True)
    p_ev.add_argument("--baseline", default=None)
    p_ev.add_argument("--split", choices=BAD.VALID_SPLITS, default="dev_2_3")
    p_ev.add_argument("--sealed-confirm-locked", action="store_true")
    p_ev.add_argument("--ablation-mode", choices=VALID_ABLATION_MODES, default="none")
    p_ev.add_argument("--n-boards", type=int, default=DEFAULT_N_BOARDS)
    p_ev.add_argument("--board-size", type=int, default=DEFAULT_BOARD_SIZE)
    p_ev.add_argument("--seed", type=int, default=BASE_SEED)
    p_ev.add_argument("--tau-cluster", type=float, default=BAD.DEFAULT_TAU_CLUSTER)
    p_ev.add_argument("--n-boot", type=int, default=2000)
    p_ev.add_argument("--out-json", type=Path, default=None)
    p_ev.add_argument(
        "--allow-unsupported-knobs",
        action="store_true",
        help="Allow profiles with unsupported #59/#22 knobs (logs warning and evaluates live Track 2 pool only).",
    )

    p_m9 = sub.add_parser("m9", help="Run Measurement M9 input-ablated Class 2B baselines on dev_2_3")
    p_m9.add_argument("--profile", default="wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    p_m9.add_argument("--split", choices=BAD.VALID_SPLITS, default="dev_2_3")
    p_m9.add_argument("--sealed-confirm-locked", action="store_true")
    p_m9.add_argument("--n-boards", type=int, default=DEFAULT_N_BOARDS)
    p_m9.add_argument("--board-size", type=int, default=DEFAULT_BOARD_SIZE)
    p_m9.add_argument("--seed", type=int, default=BASE_SEED)
    p_m9.add_argument("--tau-cluster", type=float, default=BAD.DEFAULT_TAU_CLUSTER)
    p_m9.add_argument("--n-boot", type=int, default=2000)
    p_m9.add_argument("--out-json", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "backtest":
        rep = run_historical_backtest(
            split=args.split,
            sealed_confirm_locked=bool(args.sealed_confirm_locked),
            n_boards=args.n_boards,
            board_size=args.board_size,
            base_seed=args.seed,
            tau_cluster=args.tau_cluster,
            n_boot=args.n_boot,
            out_dir=args.out_dir,
        )
        print(json.dumps(rep["checks"], indent=2))
        return 0

    if args.cmd == "m9":
        rep = run_m9_class2b_ablations(
            profile_name=args.profile,
            split=args.split,
            sealed_confirm_locked=bool(args.sealed_confirm_locked),
            n_boards=args.n_boards,
            board_size=args.board_size,
            base_seed=args.seed,
            tau_cluster=args.tau_cluster,
            n_boot=args.n_boot,
            out_json=args.out_json,
        )
        print(json.dumps(rep["diagnosis"], indent=2))
        return 0

    if args.cmd == "eval":
        BAD.validate_split_lock(args.split, sealed_confirm_locked=bool(args.sealed_confirm_locked))
        spec = profile_spec_from_json(args.profile)
        if spec.unsupported_knobs and not args.allow_unsupported_knobs:
            raise ValueError(
                f"Profile {spec.name!r} sets unsupported #59/#22 knobs {list(spec.unsupported_knobs)}. "
                "Re-run with --allow-unsupported-knobs to evaluate the live Track 2 pool explicitly."
            )
        if args.ablation_mode != "none":
            spec = replace(spec, ablation_mode=str(args.ablation_mode))
        manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
        manifest_df = BAD.filter_manifest_by_split(
            manifest_full, split=args.split, sealed_confirm_locked=bool(args.sealed_confirm_locked)
        )
        boards = sample_virtual_boards(manifest_df, n_boards=args.n_boards, board_size=args.board_size, base_seed=args.seed)
        ctx = BoardSimContext(manifest_df, tau_cluster=args.tau_cluster)
        bdn_pairs: dict[str, Any] = {}
        cand = evaluate_profile_across_boards(ctx, boards, spec, precomputed_bdn_pairs=bdn_pairs)
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "split": args.split,
            "split_summary": BAD.split_summary(manifest_full),
            "profile": strip_private_arrays(cand),
        }
        if args.baseline:
            bspec = profile_spec_from_json(args.baseline)
            base = evaluate_profile_across_boards(ctx, boards, bspec, precomputed_bdn_pairs=bdn_pairs)
            out["baseline"] = strip_private_arrays(base)
            out["comparison"] = compare_profiles(cand, base, n_boot=args.n_boot, seed=args.seed)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
