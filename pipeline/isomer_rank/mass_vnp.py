"""Wave 19A Exact-Mass Inverse-Delta 1-Step VNP Channel (`pipeline/isomer_rank/mass_vnp.py`).

Self-contained production post-stage module (default OFF, bit-exact no-op when `mass_vnp_dir` is None):
  1. Loads clean parent pool (`clean_parents.parquet`), library consensus spectra (`lib_consensus.npz`,
     `allow_pickle=False`), and empirical COCONUT->COCONUT route log-odds (`rxn_logodds.json`) from
     `mass_vnp_dir` (~134.6 MB total, zero pickle, zero CASMI, zero `final_slice_t1`).
  2. Skips molecules with `lib_max >= 0.80` (`lib_gate`) completely.
  3. Computes blind query neutral mass `M_q = median(neutral_mass(precursor_mz, adduct))` from observed
     query spectra, builds per-adduct consensus spectra, and enumerates 1-step biosynthetic products
     across all 67 `VNG.CURATED_REACTIONS` (`41` unique exact mass deltas, `[-5.0, +5.0] ppm`).
  4. Stage-1 ranking reuses already-loaded `ens4` + `W13-C1 H1` + `ps_modcos` + empirical route priors
     (zero checkpoint reloads) and keeps the tautomer-canonical Top-`K_stage2` (`25` by default).
  5. Stage-2 common-channel neural verifier reranking reuses already-loaded `GLACIER v2` (pos+neg) +
     `FIORA-timsTOF v2` (`alpha=0.14` in `combiner_v2`'s glacier slot) + `FLARE v1/v2` + `W13-C1`
     (`H1+H2`) + 2-seed `F7-AnaCross` (`lse_v1`, `formate_equal`), aligns every virtual candidate to
     the molecule's exact DB `combiner_v2` scale (`align_single_virtual_to_db_anchor`), and applies
     strict `KEEP1` (`H_top1 == 0.0000`) margin-gated placement (`shortlist` dedup, `lib_max < 0.80`).

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline import fast_chem
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import combiner, contrastive, library_match, scorers, simulated
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank.fusion import MAX_GUESSES, MOLECULE_SCHEMA, RANKED_SCHEMA

try:
    from numba import njit
except Exception:  # pragma: no cover
    def njit(*_args, **_kwargs):  # type: ignore[misc]
        def _dec(fn):
            return fn
        return _dec

# ---------------------------------------------------------------------------
# Frozen Production Modes & Audited 5-Fold Mean Non-Negative Weights
# ---------------------------------------------------------------------------

REQUIRED_ASSET_FILES: tuple[str, ...] = (
    "clean_parents.parquet",
    "lib_consensus.npz",
    "rxn_logodds.json",
)
OPTIONAL_ASSET_FILES: tuple[str, ...] = ("cascades_2step.json",)

CONSENSUS_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+CH2O2-H]-",
    "[M+K]+",
    "[M+Cl]-",
)
ADDUCT_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(CONSENSUS_ADDUCTS)}

TOP_K_PEAKS = 60
BIN_SCALE = 100.0
PREC_STRIP_DA = 1.5
MODCOS_TOL_DA = 0.02
MODCOS_MIN_MATCHED = 4
MAX_PRODUCTS_PER_PARENT = 16
PPM_LO = 5.0
PPM_HI = 5.0
DEFAULT_LIB_GATE = 0.80
MASS_VNP_SOURCE = "mass_vnp"
STAGE1_CHUNK_SIZE = 64

# Wave 20C v2 expansion constants (exact match to Phase-1/2 audited 5b benchmark)
E1_TOP_K_PRED = 3
E3_MIN_PS_LIB = 0.30
E3_K_LIB_PER_DELTA = 12
E3_K_COCO_PER_DELTA = 3
E3_K_COCO_MAX_PER_QUERY = 20
E3_MAX_STEP1 = 6
E3_MAX_STEP2 = 5
E3_MAX_TOTAL = 16

# Audited 5-fold OOF mean non-negative weights (all strictly >= 0):
# Stage 1: [z_ens4, z_h1, ps_modcos, best_logodds, log1p(n_par)]
STAGE1_WEIGHTS: tuple[float, float, float, float, float] = (
    1.0,
    0.35587,
    1.86876,
    0.35079,
    1.34313,
)
# Stage 2: [z_cv2, z_w13_h2, z_w13_h1, z_ana, ps_modcos, best_logodds, log1p(n_par)]
STAGE2_WEIGHTS: tuple[float, float, float, float, float, float, float] = (
    1.71219,
    0.46600,
    0.34154,
    0.62215,
    0.83793,
    0.45385,
    2.52558,
)

# Wave 20C v2 (5b) audited 5-fold regime-blind OOF mean non-negative weights (all strictly >= 0):
# Stage 1 (13): [z_ens4, z_h1, ps_t0, best_lo_1step, log1p(n_par_t0), log1p(n_par_t1), any_t0,
#                batch_ps_modcos, log1p(n_par_e1), ps_2step, lo_2step, log1p(n_par_e3), any_1step]
V2_STAGE1_WEIGHTS: tuple[float, ...] = (
    1.0,
    0.29282,
    1.5,
    0.32025,
    0.74322,
    0.85787,
    0.0,
    0.17668,
    0.39158,
    0.06944,
    0.00180,
    0.00354,
    0.19670,
)
# Stage 2 (15): [z_cv2, z_w13_h2, z_w13_h1, z_ana, ps_modcos, best_logodds, log1p(n_par_t0),
#                log1p(n_par_t1), any_t0, batch_ps_modcos, log1p(n_par_e1), ps_2step, lo_2step,
#                log1p(n_par_e3), any_1step]
V2_STAGE2_WEIGHTS: tuple[float, ...] = (
    1.91283,
    0.34075,
    0.29999,
    0.59458,
    0.38881,
    0.48657,
    1.79375,
    1.34532,
    0.0,
    0.07606,
    0.78951,
    0.0,
    0.02393,
    0.03945,
    0.01076,
)

# Wave 24B v2+U2 (+42 unsupervised NP reactions = 109 total on clean 1.11M Tier-0/1 parents, 0 Tier-2)
# Audited 5-fold regime-blind OOF mean non-negative weights (all strictly >= 0, 0% prior shrinkage):
# Stage 1 (14): [z_ens4, z_h1, ps_t0, best_lo_1step, log1p(n_par_t0), log1p(n_par_t1), any_t0,
#                batch_ps_modcos, log1p(n_par_e1), ps_2step, lo_2step, log1p(n_par_e3), any_1step, any_vng67]
V2_U2_STAGE1_WEIGHTS: tuple[float, ...] = (
    1.0,
    0.28248,
    1.13742,
    0.28078,
    0.67791,
    0.81199,
    0.0,
    0.08729,
    0.43514,
    0.02524,
    0.00293,
    0.00503,
    0.33863,
    0.00118,
)
# Stage 2 (16): [z_cv2, z_w13_h2, z_w13_h1, z_ana, ps_modcos, best_logodds, log1p(n_par_t0),
#                log1p(n_par_t1), any_t0, batch_ps_modcos, log1p(n_par_e1), ps_2step, lo_2step,
#                log1p(n_par_e3), any_1step, any_vng67]
V2_U2_STAGE2_WEIGHTS: tuple[float, ...] = (
    1.90976,
    0.27961,
    0.38031,
    0.62153,
    0.55008,
    0.40356,
    1.70361,
    1.39307,
    0.0,
    0.10957,
    0.71346,
    0.0,
    0.00932,
    0.02105,
    0.23241,
    0.0,
)
# Wave 27A Stage-2 C1 scale-preserving centered scorer (`C1_centered_3a_only`, 21 strictly non-negative
# frozen-mean 5-fold OOF weights; see `pipeline/results/w27a_c3_joint_scorer_placer/phase1_10k_bootstrap_report.json`).
# Centered channel physical scales (12): [s_neural_virt, rk_mean, g2_ent, g2_cos, fiora_entropy, fiora_cosine,
#                                         flare_v1, flare_v2, w13_h2, w13_h1, anacross, -abs(mass_err_ppm)]
V2_U2_C1_STAGE2_SCALES: tuple[float, ...] = (
    3.0,
    0.05,
    0.10,
    0.10,
    0.10,
    0.10,
    0.04,
    0.04,
    0.04,
    20.0,
    0.80,
    1.0,
)
# Weights (21): 12 centered spectral/mass channels + 9 route/parent features
#               [ps_modcos, batch_ps_modcos, best_logodds, log1p(n_par_t0), log1p(n_par_t1),
#                log1p(n_par_e1), lo_2step, log1p(n_par_e3), any_1step]
V2_U2_C1_STAGE2_WEIGHTS: tuple[float, ...] = (
    0.38892,
    0.43422,
    0.67624,
    0.25370,
    0.34328,
    0.06054,
    0.29537,
    0.38712,
    0.35022,
    0.12139,
    0.44956,
    0.12250,
    0.41946,
    0.13431,
    0.40238,
    1.82534,
    1.22038,
    0.69116,
    0.01408,
    0.11090,
    0.22202,
)
# Wave 30A Pure-Biogenic U3_B2_bio (+168 biogenic NP reactions = 277 total on clean 1.11M Tier-0/1
# parents, 0 Tier-2, +100 KB rxn_logodds.json; H_top1==0 across all modes).
# Audited 5-fold regime-blind OOF frozen-mean non-negative weights (all strictly >= 0, 0% prior shrinkage):
# Stage 1 (14): same schema as V2_U2_STAGE1_WEIGHTS (`phase1_stage1_prod_report.json`)
V2_U3B2_STAGE1_WEIGHTS: tuple[float, ...] = (
    1.0,
    0.24689,
    1.16128,
    0.26911,
    0.54943,
    0.71374,
    0.0,
    0.13559,
    0.42747,
    0.01313,
    0.0,
    0.01231,
    0.48572,
    0.08290,
)
# Stage 2 C1 (21): same schema as V2_U2_C1_STAGE2_WEIGHTS (`step3a_winner_selection.json`)
V2_U3B2_C1_STAGE2_WEIGHTS: tuple[float, ...] = (
    0.40702,
    0.43794,
    0.66332,
    0.25950,
    0.34601,
    0.08697,
    0.32608,
    0.38526,
    0.26085,
    0.09451,
    0.43874,
    0.06407,
    0.35318,
    0.18281,
    0.44309,
    1.60856,
    0.95413,
    0.54627,
    0.00404,
    0.03747,
    0.22943,
)

# Validated production modes from Wave 19A (bit-exact preserved), Wave 20C v2 (5b), & Wave 24B v2+U2
MASS_VNP_MODES: dict[str, dict[str, Any]] = {
    # Step A strict-gate winner on BOTH 0.501 (+0.00356) & w18e (+0.00350 -> 0.50800), 50% faster GPU!
    "k1_r2r3_t30_k25": {"k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE},
    # Ultra-conservative 1-tier (exact Ev=+0.0000, TB=+0.0000, H1=0.0000)
    "k1_r2_t30_k25": {"k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 0, "tau3": 99.0, "lib_gate": DEFAULT_LIB_GATE},
    # Full K=50 variants
    "k1_r2r3_t30_k50": {"k_stage2": 50, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE},
    "k1_r2_t30_k50": {"k_stage2": 50, "k2": 2, "tau2": 3.0, "k3": 0, "tau3": 99.0, "lib_gate": DEFAULT_LIB_GATE},
    # Wave 20C v2 (5b: Bioactive-898k 1.11M tiered + blind Batch-NB Top-3 + top-20 2-step cascades):
    # Strict KEEP1 (H_top1 == 0.0000, +0.00489 canon / +0.00969 NP-bal over 0.501, +0.00133 over w19a)
    "v2_k1_r2r3_t30_k25": {
        "k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "allow_rank1": False,
    },
    # Calibrated Rank-1 gate (unanimous 10/10 nested-OOF majority pick in cal_r1_oof_report.json:
    # r1_lib_gate=0.60, tau1=9.0, ps1_min=0.0; strict nested OOF == frozen majority:
    # base_0501 0.50933 [+0.00643], base_w18e 0.51088 [+0.00638], H_top1=0.000000 [0/8,000])
    "v2_cal_r1_r2r3_t30_k25": {
        "k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "allow_rank1": True, "tau1": 9.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
    },
    # Wave 24B v2+U2 (+42 unsupervised NP reactions = 109 total on clean 1.11M Tier-0/1 parents, 0 Tier-2):
    # Strict KEEP1 (H_top1 == 0.0000, +0.00066 [+0.00008, +0.00094] over w22b+w20c, Ev=0.00000, TB=0.00000)
    "v2_u2_k1_r2r3_t30_k25": {
        "k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "allow_rank1": False,
    },
    # Wave 24B v2+U2 + calibrated Rank-1 gate (tau1=9.0, r1_lib_gate=0.60, ps1_min=0.0;
    # +0.00066 [+0.00008, +0.00094] over w22b+w20c on both fixed cal_r1 [0.51416] & nested OOF [0.51293])
    "v2_u2_cal_r1_r2r3_t30_k25": {
        "k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "allow_rank1": True, "tau1": 9.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
    },
    # Wave 26C Monotone Suffix-Maximum Order-Preserving Two-Pointer Merge on W24B's scored Top-25 (0 CU, 0 MB, 0 s):
    # Primary Flagship (+1.0 full cliff buffer above H_top1=0 boundary, ALL strata non-negative incl. C2B=+0.00148):
    # strict nested 5-fold OOF m7=0.51603 (+0.00343 [+0.00154, +0.00599] vs w24b KEEP1; frozen 0.51623, H_top1=0.00000)
    "v2_u2_sufmax_cal_r1_t30": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 3.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
    },
    # Full Zero-Harm Frontier (tau1=2.0 on dmax, strict nested 5-fold OOF m7=0.51666 [+0.00406 vs w24b KEEP1];
    # frozen 0.51686, C2B=+0.00148, H_top1=0.00000)
    "v2_u2_sufmax_cal_r1_t20": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 2.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
    },
    # Strict KEEP1 Twin (hard assert out[0] == ("db", 0), H_top1 == 0.000000 unconditionally;
    # strict nested 5-fold OOF m7=0.51385 [+0.00125 vs w24b KEEP1], frozen C2B-safe 0.51405)
    "v2_u2_sufmax_k1": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "sufmax": True, "allow_rank1": False,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
    },
    # Wave 27A Pure Tier-0 Joint C1 Centered Virtual Scorer + Matched Forward-Model (`t0_gf05`) &
    # Rank-1 Self-Confidence Gap (`gap_p2` / `a_np`) Placement (`0 CU, 0 MB, 0 s, 0 lines outside mass_vnp.py`):
    # 1. Primary Flagship (+0.875 cliff buffer above H_top1=0 boundary; OOF m7=0.51936 / prod 0.51930,
    #    +0.00250/+0.00261 vs w26c_t20, +0.00313/+0.00324 vs w26c_t30, Ev=+0.00000 prod, C2B=+0.00063, H_top1=0)
    "v2_u2_c1_sufmax2_flag": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 3.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.3, "r1_npar_weight": 0.0,
    },
    # 2. Full-Frontier (+0.50 cliff buffer; adds a_np=0.5 Tier-0/1 parent support bonus;
    #    OOF m7=0.51965 / prod 0.51930, NP-637 +0.02543 3A / +0.03622 3B above w26c_t20, H_top1=0)
    "v2_u2_c1_sufmax2_frnt": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 3.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.3, "r1_npar_weight": 0.5,
    },
    # 3. High-Frontier tau1=2.75 (+0.25 cliff buffer; OOF m7=0.51980 / prod 0.51973,
    #    +0.00294/+0.00304 vs w26c_t20, +0.00357/+0.00367 vs w26c_t30, NP-637 +0.02857/+0.04172, H_top1=0)
    "v2_u2_c1_sufmax2_t275": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 2.75, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.3, "r1_npar_weight": 0.5,
    },
    # 4. Strict KEEP1 Twin (hard assert out[0] == ("db", 0), H_top1 == 0.000000 unconditionally;
    #    C1 scorer + t0_gf05 matched forward-model reinforcement, OOF m7=0.51485, +0.00080 vs w26c_k1)
    "v2_u2_c1_sufmax2_k1": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": False,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.0, "r1_npar_weight": 0.0,
    },
    # Wave 30A Pure-Biogenic U3_B2_bio (+168 biogenic 1-step NP reactions = 277 total on clean 1.11M Tier-0/1
    # parents, 0 Tier-2, H_top1==0 across ALL modes, C2B=+0.00005/+0.00006, NP3B=+0.0137..+0.0144 CI >> 0):
    "v2_u3b2_c1_sufmax2_flag": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "u3_b2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 3.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.3, "r1_npar_weight": 0.0,
    },
    "v2_u3b2_c1_sufmax2_frnt": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "u3_b2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": True,
        "r1_ref": "dmax", "tau1": 3.0, "ps1_min": 0.0, "r1_lib_gate": 0.60,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.3, "r1_npar_weight": 0.5,
    },
    "v2_u3b2_c1_sufmax2_k1": {
        "k_stage2": 25, "k2": 0, "tau2": 0.0, "k3": 0, "tau3": 0.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "u3_b2": True, "c1_scorer": True, "sufmax": True, "allow_rank1": False,
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "matched_g2_weight": 0.5, "matched_fiora_weight": 0.5,
        "r1_gap_weight": 0.0, "r1_npar_weight": 0.0,
    },
    # Wave 29A / 0.508 Proven High-Precision KEEP1 r2r3_t30 + C1 Scorer (strict rank-1 lock, n_r1=0, n_tail=0):
    "v2_u2_c1_r2r3_t30_k25": {
        "k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "c1_scorer": True, "allow_rank1": False,
    },
    "v2_u3b2_c1_r2r3_t30_k25": {
        "k_stage2": 25, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "lib_gate": DEFAULT_LIB_GATE,
        "v2": True, "u2": True, "u3_b2": True, "c1_scorer": True, "allow_rank1": False,
    },
}
DEFAULT_MASS_VNP_MODE = "k1_r2r3_t30_k25"

RXNS = list(VNG.CURATED_REACTIONS)
RXN_NAME_TO_IDX = {r.name: i for i, r in enumerate(RXNS)}
UNIQUE_DELTAS = list(VNG.UNIQUE_DELTAS)
DELTA_VECS = [np.asarray(d, dtype=np.int64) for d in UNIQUE_DELTAS]
DELTA_MASSES = np.array([float(VNG.DELTA_MASSES[d]) for d in UNIQUE_DELTAS], dtype=np.float64)
DELTA_RXN_INDICES = [
    [RXN_NAME_TO_IDX[r.name] for r in VNG.REACTIONS_BY_DELTA[d]]
    for d in UNIQUE_DELTAS
]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_mode_params(mode: str | None) -> tuple[str, dict[str, Any]]:
    name = DEFAULT_MASS_VNP_MODE if (mode is None or not str(mode).strip()) else str(mode).strip()
    if name not in MASS_VNP_MODES:
        raise ValueError(f"mass_vnp_mode {name!r}: one of {tuple(MASS_VNP_MODES)}")
    return name, dict(MASS_VNP_MODES[name])


# ---------------------------------------------------------------------------
# Fast Greedy Shifted ModCos on Consensus Spectra (pre-sqrt, unit L2)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _cons_shifted_modcos_one(
    am: np.ndarray,
    ai: np.ndarray,
    bm: np.ndarray,
    bi: np.ndarray,
    shift: float,
    tol: float,
    min_matched: int,
) -> float:
    na = am.shape[0]
    nb = bm.shape[0]
    if na == 0 or nb == 0:
        return 0.0
    use_shift = abs(shift) > 1e-6
    slack = 1e-9

    n = 0
    j0 = 0
    for i in range(na):
        lo = am[i] - tol - slack
        hi = am[i] + tol + slack
        while j0 < nb and bm[j0] < lo:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= hi:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - shift
            lo = target - tol - slack
            hi = target + tol + slack
            while j0 < nb and bm[j0] < lo:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= hi:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    n += 1
                j += 1
    if n < min_matched:
        return 0.0

    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        lo = am[i] - tol - slack
        hi = am[i] + tol + slack
        while j0 < nb and bm[j0] < lo:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= hi:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = float(ai[i]) * float(bi[j])
                k += 1
            j += 1
    if use_shift:
        j0 = 0
        for i in range(na):
            target = am[i] - shift
            lo = target - tol - slack
            hi = target + tol + slack
            while j0 < nb and bm[j0] < lo:
                j0 += 1
            j = j0
            while j < nb and bm[j] <= hi:
                if abs(target - bm[j]) <= tol and abs(am[i] - bm[j]) > tol:
                    pi[k] = i
                    pj[k] = j
                    w[k] = float(ai[i]) * float(bi[j])
                    k += 1
                j += 1

    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    matched = 0
    for t in range(k):
        p = order[t]
        ia = pi[p]
        jb = pj[p]
        if used_a[ia] or used_b[jb]:
            continue
        used_a[ia] = True
        used_b[jb] = True
        s += w[p]
        matched += 1
    if matched < min_matched:
        return 0.0
    return 1.0 if s > 1.0 else s


# ---------------------------------------------------------------------------
# Clean Asset Loading (Cached per Run; Zero Pickle)
# ---------------------------------------------------------------------------

def load_mass_vnp_assets(
    mass_vnp_dir: str | Path,
    *,
    cache: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Load clean parent pool, library consensus spectra (`allow_pickle=False`), and route log-odds."""
    d = Path(mass_vnp_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"mass_vnp_dir does not exist or is not a directory: {d}")
    for fn in REQUIRED_ASSET_FILES:
        if not (d / fn).is_file():
            raise FileNotFoundError(f"mass_vnp_dir {d} missing required asset: {fn}")

    ckey = ("mass_vnp_assets", str(d.resolve()))
    if cache is not None and ckey in cache:
        return cache[ckey]

    t0 = time.time()
    p_path = d / "clean_parents.parquet"
    l_path = d / "lib_consensus.npz"
    r_path = d / "rxn_logodds.json"

    shas = {fn: _file_sha256(d / fn) for fn in REQUIRED_ASSET_FILES}
    p_cols_avail = set(pq.read_schema(p_path).names)
    has_parent_tier = "parent_tier" in p_cols_avail
    read_cols = ["exact_mass", "formula_key", "ik14", "comp_key", "smiles", "in_coconut", "in_lib"]
    if has_parent_tier:
        read_cols.append("parent_tier")
    parents = pd.read_parquet(p_path, columns=read_cols)
    p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)
    if len(p_mass) > 1 and not bool(np.all(np.diff(p_mass) >= -1e-12)):
        ord_m = np.argsort(p_mass, kind="mergesort")
        parents = parents.iloc[ord_m].reset_index(drop=True)
        p_mass = parents["exact_mass"].to_numpy(dtype=np.float64)

    with np.load(l_path, allow_pickle=False) as lz:
        lib_ck_list = [x.decode("ascii") for x in lz["comp_keys"].tolist()]
        lib_koff = lz["key_offsets"].copy()
        lib_eaid = lz["entry_adduct_id"].copy()
        lib_eprec = lz["entry_prec_mz"].copy()
        lib_poff = lz["peak_offsets"].copy()
        lib_pmz = lz["peak_mz"].copy()
        lib_pit = lz["peak_it"].copy()

    raw_lo = json.loads(r_path.read_text(encoding="utf-8"))
    lo_map = raw_lo.get("logodds", raw_lo) if isinstance(raw_lo, dict) else {}
    rxn_logodds = np.array([float(lo_map.get(r.name, 0.0)) for r in RXNS], dtype=np.float64)

    # Optional Wave 24B unsupervised U2 NP reactions on Tier-0/1 clean parents (`rxn_logodds.json["u2_reactions"]`)
    u2_rxns: list[VNG.Reaction] = list(RXNS)
    u2_rxn_lo_list: list[float] = [float(x) for x in rxn_logodds.tolist()]
    u2_rxn_is_vng67: list[bool] = [True] * len(RXNS)
    u2_rxn_max_prods: list[int] = [int(MAX_PRODUCTS_PER_PARENT)] * len(RXNS)
    raw_u2 = raw_lo.get("u2_reactions") if isinstance(raw_lo, dict) else None
    n_u2_rxns = 0
    if isinstance(raw_u2, dict) and raw_u2:
        seen_rnames = set(RXN_NAME_TO_IDX.keys())
        for rname, rmeta in sorted(raw_u2.items()):
            rname_s = str(rname)
            if rname_s in seen_rnames or not isinstance(rmeta, Mapping):
                continue
            smirks_s = str(rmeta.get("smirks") or "").strip()
            delta_raw = rmeta.get("delta")
            if not smirks_s or not isinstance(delta_raw, Sequence) or len(delta_raw) != len(rules.ELEMENTS):
                raise ValueError(f"Invalid u2_reaction entry {rname_s!r} in {r_path}")
            delta_tup = tuple(int(x) for x in delta_raw)
            max_p = max(1, min(MAX_PRODUCTS_PER_PARENT, int(rmeta.get("max_products_per_parent", 8))))
            lo_u = float(rmeta.get("log_odds", rmeta.get("logodds", 0.0)))
            rxn_obj = VNG.Reaction(
                name=rname_s,
                smirks=smirks_s,
                delta=delta_tup,
                category=str(rmeta.get("category", "u2_np")),
                priority=1,
                max_products_per_parent=max_p,
            )
            seen_rnames.add(rname_s)
            u2_rxns.append(rxn_obj)
            u2_rxn_lo_list.append(lo_u)
            u2_rxn_is_vng67.append(False)
            u2_rxn_max_prods.append(max_p)
            n_u2_rxns += 1
    has_u2_reactions = n_u2_rxns > 0
    u2_rxn_logodds = np.asarray(u2_rxn_lo_list, dtype=np.float64)
    u2_delta_map: dict[tuple[int, ...], list[int]] = {d: [] for d in UNIQUE_DELTAS}
    for ri, rxn_obj in enumerate(u2_rxns):
        u2_delta_map.setdefault(rxn_obj.delta, []).append(ri)
    u2_unique_deltas = list(UNIQUE_DELTAS) + sorted(d for d in u2_delta_map if d not in set(UNIQUE_DELTAS))
    u2_delta_vecs = [np.asarray(d, dtype=np.int64) for d in u2_unique_deltas]
    u2_delta_masses = np.array([float(v.astype(np.float64) @ rules.MASSES) for v in u2_delta_vecs], dtype=np.float64)
    u2_delta_rxn_indices = [u2_delta_map[d] for d in u2_unique_deltas]

    # Optional Wave 20C 2-step biochemical cascades (strict-new top-20 deltas, zero eval reads)
    cascades_2step: list[dict[str, Any]] = []
    c_path = d / "cascades_2step.json"
    has_cascades_2step = c_path.is_file()
    if has_cascades_2step:
        shas["cascades_2step.json"] = _file_sha256(c_path)
        raw_c2 = json.loads(c_path.read_text(encoding="utf-8"))
        c_items = raw_c2.get("selected_cascades") or raw_c2.get("all_ranked_top50", [])[:20]
        one_step_set = set(UNIQUE_DELTAS)
        for item in c_items[:20]:
            d_tup = tuple(int(x) for x in item["delta"])
            if d_tup in one_step_set:
                continue
            pairs: list[tuple[int, int, float]] = []
            for pr in item.get("top_pairs", [])[:4]:
                r1_i = RXN_NAME_TO_IDX.get(str(pr.get("r1", "")))
                r2_i = RXN_NAME_TO_IDX.get(str(pr.get("r2", "")))
                if r1_i is not None and r2_i is not None:
                    pairs.append((int(r1_i), int(r2_i), float(pr.get("logodds", 0.0))))
            if not pairs:
                continue
            d_arr = np.asarray(d_tup, dtype=np.int64)
            cascades_2step.append({
                "cid": len(cascades_2step),
                "delta": d_arr,
                "delta_mass": float(d_arr.astype(np.float64) @ rules.MASSES),
                "delta_str": str(item.get("delta_str", "")),
                "logodds": float(item.get("logodds", 0.0)),
                "pairs": pairs,
            })

    lib_ck_to_idx = {ck: i for i, ck in enumerate(lib_ck_list)}
    p_ck = parents["comp_key"].astype(str).tolist()
    p_ik = parents["ik14"].astype(str).tolist()
    p_smi = parents["smiles"].astype(str).tolist()
    p_fk = parents["formula_key"].to_numpy(dtype=np.uint64)
    p_coco = parents["in_coconut"].to_numpy(dtype=bool)
    p_lib = parents["in_lib"].to_numpy(dtype=bool)
    p_tier = (
        parents["parent_tier"].to_numpy(dtype=np.uint8)
        if has_parent_tier
        else np.zeros(len(p_mass), dtype=np.uint8)
    )
    p_lib_kidx = np.array([lib_ck_to_idx.get(ck, -1) for ck in p_ck], dtype=np.int32)
    n_tier2_parents = int(np.sum(p_tier == 2))

    assets = {
        "dir": str(d.resolve()),
        "sha256": shas,
        "p_mass": p_mass,
        "p_fk": p_fk,
        "p_ck": p_ck,
        "p_ik": p_ik,
        "p_smi": p_smi,
        "p_coco": p_coco,
        "p_lib": p_lib,
        "p_tier": p_tier,
        "has_parent_tier": has_parent_tier,
        "n_tier2_parents": n_tier2_parents,
        "p_lib_kidx": p_lib_kidx,
        "lib_ck_list": lib_ck_list,
        "lib_koff": lib_koff,
        "lib_eaid": lib_eaid,
        "lib_eprec": lib_eprec,
        "lib_poff": lib_poff,
        "lib_pmz": lib_pmz,
        "lib_pit": lib_pit,
        "rxn_logodds": rxn_logodds,
        "has_u2_reactions": has_u2_reactions,
        "n_u2_rxns": n_u2_rxns,
        "u2_rxns": u2_rxns,
        "u2_rxn_logodds": u2_rxn_logodds,
        "u2_rxn_is_vng67": u2_rxn_is_vng67,
        "u2_rxn_max_prods": u2_rxn_max_prods,
        "u2_delta_vecs": u2_delta_vecs,
        "u2_delta_masses": u2_delta_masses,
        "u2_delta_rxn_indices": u2_delta_rxn_indices,
        "cascades_2step": cascades_2step,
        "has_cascades_2step": has_cascades_2step,
        "n_parents": len(p_mass),
        "n_lib_keys": len(lib_ck_list),
    }
    if cache is not None:
        cache[ckey] = assets
    log(
        f"  mass_vnp: loaded {len(p_mass):,} clean parents (tiered={has_parent_tier}, t2={n_tier2_parents:,}) + "
        f"{len(lib_ck_list):,} lib consensus keys + {len(u2_rxns)} rxns (+{n_u2_rxns} u2) + "
        f"{len(cascades_2step)} 2-step cascades from {d.name} in {time.time() - t0:.2f} s"
    )
    return assets


# ---------------------------------------------------------------------------
# Blind Neutral Mass, Query Consensus Spectra & Exact-Mass 1-Step Enumeration
# ---------------------------------------------------------------------------

def neutral_mass_from_precursor(precursor_mz: float, adduct: str) -> float:
    """Blind neutral mass `M_q` from observed `(precursor_mz, adduct)` matching `clean/adducts.py`."""
    ad = norm_adduct(adduct)
    if ad is None or ad not in ADDUCTS:
        return float("nan")
    z, n_m, shift = ADDUCTS[ad]
    if n_m <= 0 or z == 0:
        return float("nan")
    nm = (float(precursor_mz) * abs(int(z)) - float(shift)) / int(n_m)
    return nm if (math.isfinite(nm) and nm > 0.0) else float("nan")


def build_query_blind_masses_and_consensus(
    spec: Mapping[str, Any],
    eligible_mols: Sequence[int],
) -> tuple[dict[int, float], dict[int, list[tuple[int, float, np.ndarray, np.ndarray]]]]:
    """Compute blind neutral mass `M_q` and per-adduct consensus MS2 spectra for eligible molecules."""
    elig_set = set(int(m) for m in eligible_mols)
    smol = np.asarray(spec["mol"], dtype=np.int64)
    sadd = spec["adduct"]
    sprec = np.asarray(spec["precursor_mz"], dtype=np.float64)
    soff = np.asarray(spec["off"], dtype=np.int64)
    smz = np.asarray(spec["mz"], dtype=np.float64)
    sit = np.asarray(spec["it"], dtype=np.float64)

    nm_by_m: dict[int, list[float]] = {m: [] for m in elig_set}
    bins_acc: dict[tuple[int, int], dict[int, float]] = {}
    precs_acc: dict[tuple[int, int], list[float]] = defaultdict(list)

    for si in range(len(smol)):
        mi = int(smol[si])
        if mi not in elig_set:
            continue
        pmz = float(sprec[si])
        if not (math.isfinite(pmz) and pmz > 0.0):
            continue
        ad_raw = str(sadd[si]) if sadd[si] is not None else ""
        ad = norm_adduct(ad_raw)
        if ad is not None and ad in ADDUCTS:
            nm = neutral_mass_from_precursor(pmz, ad)
            if math.isfinite(nm) and nm > 0.0:
                nm_by_m[mi].append(float(nm))
        aid = ADDUCT_TO_IDX.get(ad) if ad is not None else None
        if aid is None:
            continue
        p0, p1 = int(soff[si]), int(soff[si + 1])
        if p1 <= p0:
            continue
        mz_a = smz[p0:p1]
        it_a = sit[p0:p1]
        ok = (mz_a < (pmz - PREC_STRIP_DA)) & (it_a > 0.0) & np.isfinite(mz_a) & np.isfinite(it_a)
        if not ok.any():
            continue
        mz_f = mz_a[ok]
        w = np.sqrt(it_a[ok])
        wn = float(np.linalg.norm(w))
        if not (math.isfinite(wn) and wn > 0.0):
            continue
        w = w / wn
        b_ids = np.rint(mz_f * BIN_SCALE).astype(np.int64)
        kp = (mi, aid)
        d = bins_acc.get(kp)
        if d is None:
            d = {}
            bins_acc[kp] = d
        for bi, wi in zip(b_ids.tolist(), w.tolist()):
            d[bi] = d.get(bi, 0.0) + wi
        precs_acc[kp].append(pmz)

    blind_mq: dict[int, float] = {}
    for mi, nms in nm_by_m.items():
        if nms:
            blind_mq[mi] = float(np.median(nms))

    q_cons: dict[int, list[tuple[int, float, np.ndarray, np.ndarray]]] = {m: [] for m in elig_set}
    for (mi, aid), d in sorted(bins_acc.items()):
        if len(d) > TOP_K_PEAKS:
            items = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_K_PEAKS]
            items.sort(key=lambda kv: kv[0])
        else:
            items = sorted(d.items(), key=lambda kv: kv[0])
        bmz = np.array([b / BIN_SCALE for b, _ in items], dtype=np.float32)
        bit = np.array([v for _, v in items], dtype=np.float32)
        norm = float(np.linalg.norm(bit))
        if norm > 0.0:
            bit /= np.float32(norm)
        q_cons[mi].append((int(aid), float(np.median(precs_acc[(mi, aid)])), bmz, bit))

    return blind_mq, q_cons


def _extract_hidden_keys_by_mol(
    mode_reference,
    mode_hide,
    molecules: Sequence[str],
) -> tuple[bool, dict[int, frozenset[str]]]:
    """Resolve `mode_hide` into per-molecule hidden library keys (`comp_key` / `ik14`[:14]) so
    `ps_modcos` never leaks hidden/noref library spectra during dev evaluation or live runs.

    Returns `(allow_lib_consensus, hidden_ik14_by_mol_idx)`.
    """
    if mode_reference is None:
        return False, {}
    if mode_hide is None:
        return True, {}
    from pipeline.isomer_rank.reference import Reference
    ref = mode_reference if isinstance(mode_reference, Reference) else Reference(mode_reference)
    codes, _ = library_match.read_hide(mode_hide, [str(m) for m in molecules], ref)
    if len(codes) == 0:
        return True, {}
    by_mi: dict[int, set[str]] = defaultdict(set)
    ref_n = int(ref.n)
    for code in codes.tolist():
        mi = int(code // ref_n)
        s_row = int(code % ref_n)
        k_str = str(ref.keys[int(ref.spectrum_key[s_row])])[:14]
        if k_str:
            by_mi[mi].add(k_str)
    return True, {mi: frozenset(ks) for mi, ks in by_mi.items()}


def _ps_modcos_one_parent(
    q_entries: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
    lib_kidx: int,
    assets: Mapping[str, Any],
) -> float:
    if lib_kidx < 0 or not q_entries:
        return 0.0
    la, lb = int(assets["lib_koff"][lib_kidx]), int(assets["lib_koff"][lib_kidx + 1])
    if lb <= la:
        return 0.0
    best = 0.0
    eaid = assets["lib_eaid"]
    eprec = assets["lib_eprec"]
    poff = assets["lib_poff"]
    pmz = assets["lib_pmz"]
    pit = assets["lib_pit"]
    for q_aid, q_prec, q_m, q_i in q_entries:
        for le in range(la, lb):
            if int(eaid[le]) != q_aid:
                continue
            lp0, lp1 = int(poff[le]), int(poff[le + 1])
            if lp1 <= lp0:
                continue
            sc = float(
                _cons_shifted_modcos_one(
                    q_m,
                    q_i,
                    pmz[lp0:lp1],
                    pit[lp0:lp1],
                    float(q_prec - float(eprec[le])),
                    MODCOS_TOL_DA,
                    MODCOS_MIN_MATCHED,
                )
            )
            if sc > best:
                best = sc
    return best


def _enumerate_one_mol(
    mi: int,
    mq: float,
    q_entries: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
    allow_lib: bool,
    hidden_keys: frozenset[str],
    assets: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Exact-mass inverse-delta 1-step VNP enumeration for one molecule."""
    from rdkit import Chem

    p_mass = assets["p_mass"]
    p_fk = assets["p_fk"]
    p_ck = assets["p_ck"]
    p_ik = assets["p_ik"]
    p_smi = assets["p_smi"]
    p_coco = assets["p_coco"]
    p_lib = assets["p_lib"]
    p_tier = assets.get("p_tier")
    p_lib_kidx = assets["p_lib_kidx"]
    rxn_logodds = assets["rxn_logodds"]

    # Map unique product SMILES -> aggregated parent metadata
    prod_map: dict[str, dict[str, Any]] = {}
    ps_memo: dict[int, float] = {}
    mol_cache: dict[int, tuple[Any, np.ndarray] | None] = {}

    for di, dm in enumerate(DELTA_MASSES.tolist()):
        target_p = mq - dm
        if target_p < 30.0:
            continue
        # Product mass M_prod = M_p + dm lies in [M_q * (1 - ppm_lo*1e-6), M_q * (1 + ppm_hi*1e-6)]
        # <=> M_p in [M_q - dm - M_q*ppm_lo*1e-6, M_q - dm + M_q*ppm_hi*1e-6]
        lo_m = target_p - mq * PPM_LO * 1e-6
        hi_m = target_p + mq * PPM_HI * 1e-6
        a = int(np.searchsorted(p_mass, lo_m, side="left"))
        b = int(np.searchsorted(p_mass, hi_m, side="right"))
        if b <= a:
            continue
        rxn_idxs = DELTA_RXN_INDICES[di]
        dvec = DELTA_VECS[di]

        for pi in range(a, b):
            if p_tier is not None and int(p_tier[pi]) != 0:
                continue
            if pi not in mol_cache:
                m_rd = Chem.MolFromSmiles(p_smi[pi])
                if m_rd is None:
                    mol_cache[pi] = None
                else:
                    # Decode parent formula vector from formula_key for fast delta check
                    pv = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
                    mol_cache[pi] = (m_rd, pv)
            cached = mol_cache[pi]
            if cached is None:
                continue
            m_rd, pv = cached
            target_counts = pv + dvec
            if (target_counts < 0).any() or (target_counts > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(target_counts[None, :])[0])
            mass_err_ppm = float(((float(p_mass[pi]) + dm) - mq) / mq * 1e6)

            # Parent spectrum shifted ModCos (memoized per parent, honoring mode_hide!)
            if allow_lib:
                lk = int(p_lib_kidx[pi])
                if lk >= 0 and (p_ck[pi][:14] in hidden_keys or p_ik[pi][:14] in hidden_keys):
                    ps_val = 0.0
                elif lk >= 0:
                    ps_val = ps_memo.get(lk, -1.0)
                    if ps_val < 0.0:
                        ps_val = _ps_modcos_one_parent(q_entries, lk, assets)
                        ps_memo[lk] = ps_val
                else:
                    ps_val = 0.0
            else:
                ps_val = 0.0

            is_coco = bool(p_coco[pi])
            is_lib = bool(p_lib[pi])
            par_ck = p_ck[pi]

            for ri in rxn_idxs:
                rxn = RXNS[ri]
                lo_val = float(rxn_logodds[ri])
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, target_counts, max_products=MAX_PRODUCTS_PER_PARENT)
                if not prods:
                    continue
                for smi_out in prods:
                    rec = prod_map.get(smi_out)
                    if rec is None:
                        prod_map[smi_out] = {
                            "mol_idx": mi,
                            "smiles": smi_out,
                            "formula_key": tfk,
                            "mass_err_ppm": mass_err_ppm,
                            "parents": {par_ck},
                            "best_logodds": lo_val,
                            "ps_modcos": ps_val,
                            "any_coco": is_coco,
                            "any_lib": is_lib,
                            "best_rxn": rxn.name,
                            "best_parent_comp_key": par_ck,
                        }
                    else:
                        rec["parents"].add(par_ck)
                        if lo_val > rec["best_logodds"]:
                            rec["best_logodds"] = lo_val
                            rec["best_rxn"] = rxn.name
                        if ps_val > rec["ps_modcos"]:
                            rec["ps_modcos"] = ps_val
                            rec["best_parent_comp_key"] = par_ck
                        if is_coco:
                            rec["any_coco"] = True
                        if is_lib:
                            rec["any_lib"] = True

    out: list[dict[str, Any]] = []
    for rec in prod_map.values():
        rec["n_par"] = len(rec.pop("parents"))
        out.append(rec)
    return out


# Worker globals for safe `spawn` multiprocessing (ZERO fork-after-CUDA!)
_MP_ASSETS: Mapping[str, Any] | None = None
_MP_ALLOW_LIB: bool = True
_MP_USE_U2: bool = False
_RDKIT_GENS: tuple[Any, Any, Any] | None = None


def _can_spawn() -> bool:
    """True only when `multiprocessing` 'spawn' workers can safely import `__main__`.

    Returns False in IPython/Kaggle interactive cells (`__main__.__file__` absent), `-c`,
    or `<stdin>`, where `get_context('spawn').Pool(...)` would respawn in a loop.
    """
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(isinstance(main_file, str) and main_file and os.path.isfile(main_file))


def _init_rdkit_worker() -> None:
    """Initialize spawned pure-RDKit worker: silence RDKit logs and cap nested BLAS/OMP threads."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def _init_spawn_enum_worker(mass_vnp_dir: str, allow_lib: bool, use_u2: bool = False) -> None:
    """Initialize spawned enumeration worker by loading `mass_vnp` assets once per worker."""
    global _MP_ASSETS, _MP_ALLOW_LIB, _MP_USE_U2
    _init_rdkit_worker()
    _MP_ASSETS = load_mass_vnp_assets(mass_vnp_dir)
    _MP_ALLOW_LIB = bool(allow_lib)
    _MP_USE_U2 = bool(use_u2)


def _mp_enum_worker(task: tuple[int, float, list, frozenset[str]]) -> tuple[int, list[dict[str, Any]], bool]:
    mi, mq, q_entries, hidden_keys = task
    assert _MP_ASSETS is not None
    try:
        return mi, _enumerate_one_mol(mi, mq, q_entries, _MP_ALLOW_LIB, hidden_keys, _MP_ASSETS), False
    except Exception:
        return mi, [], True


def enumerate_eligible_molecules(
    eligible_mols: Sequence[int],
    blind_mq: Mapping[int, float],
    q_cons: Mapping[int, list[tuple[int, float, np.ndarray, np.ndarray]]],
    allow_lib: bool,
    hidden_by_mi: Mapping[int, frozenset[str]],
    assets: Mapping[str, Any],
    *,
    workers: int = 1,
    errors_out: list[int] | None = None,
    enum_pool: Any | None = None,
) -> list[dict[str, Any]]:
    """Enumerate 1-step VNP candidates across all eligible molecules (per-molecule fail-safe, spawn-only)."""
    tasks = [
        (int(mi), float(blind_mq[int(mi)]), q_cons.get(int(mi), []), hidden_by_mi.get(int(mi), frozenset()))
        for mi in eligible_mols
        if int(mi) in blind_mq
    ]
    if not tasks:
        return []

    all_rows: list[dict[str, Any]] = []
    if enum_pool is not None:
        try:
            for mi_r, rows_m, had_err in enum_pool.map(_mp_enum_worker, tasks, chunksize=1):
                if had_err:
                    if errors_out is not None:
                        errors_out.append(int(mi_r))
                else:
                    all_rows.extend(rows_m)
            return all_rows
        except Exception:
            all_rows.clear()

    n_w = min(max(1, int(workers)), len(tasks))
    asset_dir = assets.get("dir") if isinstance(assets, Mapping) else None
    if n_w > 1 and len(tasks) >= 16 and _can_spawn() and asset_dir and Path(str(asset_dir)).is_dir():
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(n_w, initializer=_init_spawn_enum_worker, initargs=(str(asset_dir), bool(allow_lib))) as pool:
                for mi_r, rows_m, had_err in pool.map(_mp_enum_worker, tasks, chunksize=1):
                    if had_err:
                        if errors_out is not None:
                            errors_out.append(int(mi_r))
                    else:
                        all_rows.extend(rows_m)
            return all_rows
        except Exception:
            all_rows.clear()

    for mi, mq, qe, hk in tasks:
        try:
            all_rows.extend(_enumerate_one_mol(mi, mq, qe, allow_lib, hk, assets))
        except Exception:
            if errors_out is not None:
                errors_out.append(int(mi))
    return all_rows


# ---------------------------------------------------------------------------
# Wave 20C v2 (5b) Expansions: E2 Tiered Bioactive + E1 Blind Batch-NB + E3 2-Step Cascades
# ---------------------------------------------------------------------------

def _batch_nb_shifted_modcos(
    q_entries_a: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
    q_entries_b: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
) -> float:
    """Same-instrument shifted ModCos between query A and test-batch neighbor B consensus spectra."""
    if not q_entries_a or not q_entries_b:
        return 0.0
    best = 0.0
    for aid_a, prec_a, m_a, i_a in q_entries_a:
        for aid_b, prec_b, m_b, i_b in q_entries_b:
            if aid_a != aid_b:
                continue
            sc = float(
                _cons_shifted_modcos_one(
                    m_a,
                    i_a,
                    m_b,
                    i_b,
                    float(prec_a - prec_b),
                    MODCOS_TOL_DA,
                    MODCOS_MIN_MATCHED,
                )
            )
            if sc > best:
                best = sc
    return best


def _build_blind_neighbor_index(
    n_mol: int,
    all_blind_mq: Mapping[int, float],
    ranked_rows_by_mol: Mapping[int, list[dict[str, Any]]],
    *,
    top_k_pred: int = E1_TOP_K_PRED,
) -> dict[str, Any]:
    """Build mass-sorted index of strictly blind DB Top-K predictions across the test batch."""
    nb_mols: list[int] = []
    nb_masses: list[float] = []
    nb_preds: list[list[tuple[str, str]]] = []
    for mi in range(n_mol):
        mq = all_blind_mq.get(mi)
        if mq is None or not (math.isfinite(mq) and mq > 0.0):
            continue
        rows = ranked_rows_by_mol.get(mi)
        if not rows:
            continue
        sorted_rows = sorted(rows, key=lambda r: int(r["rank"]))
        picks: list[tuple[str, str]] = []
        seen_k: set[str] = set()
        for r in sorted_rows:
            kk = str(r.get("key") or "")
            smi = str(r.get("smiles") or "")
            if not kk or not smi or kk in seen_k:
                continue
            seen_k.add(kk)
            picks.append((kk, smi))
            if len(picks) >= top_k_pred:
                break
        if not picks:
            continue
        nb_mols.append(mi)
        nb_masses.append(float(mq))
        nb_preds.append(picks)
    if not nb_mols:
        return {"masses": np.zeros(0, dtype=np.float64), "mols": [], "preds": []}
    m_arr = np.asarray(nb_masses, dtype=np.float64)
    ord_m = np.argsort(m_arr, kind="mergesort")
    return {
        "masses": m_arr[ord_m],
        "mols": [nb_mols[int(i)] for i in ord_m.tolist()],
        "preds": [nb_preds[int(i)] for i in ord_m.tolist()],
    }


def _enumerate_e1_batch_nb_one_mol(
    mi_a: int,
    mq_a: float,
    q_entries_a: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
    nb_index: Mapping[str, Any],
    all_q_cons: Mapping[int, list[tuple[int, float, np.ndarray, np.ndarray]]],
    rxn_logodds: np.ndarray,
    mol_ids: Sequence[str],
    mol_cache: dict[str, tuple[Any, np.ndarray | None]],
    *,
    hidden_keys: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Enumerate strictly blind test-batch shifted-spectrum neighbor edits for query `mi_a` (0 self-edits!)."""
    nb_masses: np.ndarray = nb_index["masses"]
    if len(nb_masses) == 0 or not (math.isfinite(mq_a) and mq_a > 0.0):
        return {}
    nb_mols: list[int] = nb_index["mols"]
    nb_preds: list[list[tuple[str, str]]] = nb_index["preds"]
    mol_id_a = str(mol_ids[mi_a])
    dm_lo = mq_a * PPM_LO * 1e-6
    dm_hi = mq_a * PPM_HI * 1e-6

    agg: dict[str, dict[str, Any]] = {}
    bmc_memo: dict[int, float] = {}

    for di, dm in enumerate(DELTA_MASSES.tolist()):
        target_mb = mq_a - dm
        if target_mb < 30.0:
            continue
        i0 = int(np.searchsorted(nb_masses, target_mb - dm_lo, side="left"))
        i1 = int(np.searchsorted(nb_masses, target_mb + dm_hi, side="right"))
        if i1 <= i0:
            continue
        dvec = DELTA_VECS[di]
        r_idxs = DELTA_RXN_INDICES[di]

        for pos in range(i0, i1):
            mi_b = nb_mols[pos]
            if mi_b == mi_a or str(mol_ids[mi_b]) == mol_id_a:
                continue
            bmc = bmc_memo.get(mi_b)
            if bmc is None:
                bmc = _batch_nb_shifted_modcos(q_entries_a, all_q_cons.get(mi_b, ()))
                bmc_memo[mi_b] = bmc

            for pk, psmi in nb_preds[pos]:
                if hidden_keys and str(pk)[:14] in hidden_keys:
                    continue
                cached = mol_cache.get(psmi)
                if cached is None:
                    pmol = VNG._prepare_parent_mol(psmi)
                    pc = VNG._mol_neutral_counts(pmol) if pmol is not None else None
                    cached = (pmol, pc)
                    mol_cache[psmi] = cached
                pmol, pc = cached
                if pmol is None or pc is None:
                    continue
                tc = pc + dvec
                if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                    continue
                if not rules.valid(tc.reshape(1, -1))[0]:
                    continue
                tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
                pred_mass = float(rules.mass_of(tc.reshape(1, -1))[0])
                prod_ppm = float((pred_mass - mq_a) / mq_a * 1e6)
                par_id = (mi_b, pk)

                for ri in r_idxs:
                    rxn = RXNS[ri]
                    prods = VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=MAX_PRODUCTS_PER_PARENT)
                    if not prods:
                        continue
                    lo_val = float(rxn_logodds[ri])
                    for smi_out in prods:
                        rec = agg.get(smi_out)
                        if rec is None:
                            agg[smi_out] = {
                                "mol_idx": mi_a,
                                "smiles": smi_out,
                                "formula_key": tc_key,
                                "mass_err_ppm": prod_ppm,
                                "parents_e1": {par_id},
                                "batch_ps_modcos": bmc,
                                "best_lo_e1": lo_val,
                                "best_rxn": rxn.name,
                            }
                        else:
                            rec["parents_e1"].add(par_id)
                            if bmc > rec["batch_ps_modcos"]:
                                rec["batch_ps_modcos"] = bmc
                            if lo_val > rec["best_lo_e1"]:
                                rec["best_lo_e1"] = lo_val
                                rec["best_rxn"] = rxn.name

    for rec in agg.values():
        rec["n_par_e1"] = len(rec.pop("parents_e1"))
    return agg


def _enumerate_v2_e2_and_e3_screen_one_mol(
    mi: int,
    mq: float,
    q_entries: Sequence[tuple[int, float, np.ndarray, np.ndarray]],
    allow_lib: bool,
    hidden_keys: frozenset[str],
    assets: Mapping[str, Any],
    *,
    use_u2: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]], list[tuple[int, int]]]:
    """Wave 20C v2 / Wave 24B U2 Tier-0/1 per-molecule enumeration:
      1. E2: 1-step biosynthetic products across Tier-0 (COCONUT+lib) + Tier-1 (Bioactive-898k) clean parents.
         When `use_u2=True`, expands strictly to the `67 + 42 = 109` unsupervised NP reactions on Tier-0/1 ONLY
         (never touching Tier-2 parents) and tracks `any_vng67` provenance.
      2. E3 Phase-A: exact-mass inverse-delta screening of the 20 strict-new 2-step cascades on Tier-0 parents
         (keeping top-12 library parents with `ps_modcos >= 0.30` per cascade + in-window COCONUT parents for
         chunk-batched `ens4` pre-screening).
    """
    from rdkit import Chem

    p_mass = assets["p_mass"]
    p_fk = assets["p_fk"]
    p_ck = assets["p_ck"]
    p_ik = assets["p_ik"]
    p_smi = assets["p_smi"]
    p_coco = assets["p_coco"]
    p_lib = assets["p_lib"]
    p_tier = assets.get("p_tier")
    p_lib_kidx = assets["p_lib_kidx"]
    cascades = assets.get("cascades_2step") or ()

    if use_u2:
        if not assets.get("has_u2_reactions"):
            raise ValueError("use_u2=True requires rxn_logodds.json with non-empty 'u2_reactions'")
        rxns_use = assets["u2_rxns"]
        rxn_lo_use = assets["u2_rxn_logodds"]
        rxn_is_vng67 = assets["u2_rxn_is_vng67"]
        rxn_max_prods = assets["u2_rxn_max_prods"]
        delta_masses_use = assets["u2_delta_masses"]
        delta_vecs_use = assets["u2_delta_vecs"]
        delta_rxn_idxs_use = assets["u2_delta_rxn_indices"]
    else:
        rxns_use = RXNS
        rxn_lo_use = assets["rxn_logodds"]
        rxn_is_vng67 = None
        rxn_max_prods = None
        delta_masses_use = DELTA_MASSES
        delta_vecs_use = DELTA_VECS
        delta_rxn_idxs_use = DELTA_RXN_INDICES

    prod_map: dict[str, dict[str, Any]] = {}
    ps_memo: dict[int, float] = {}
    mol_cache: dict[int, tuple[Any, np.ndarray] | None] = {}

    def _get_ps(pi: int) -> float:
        if not allow_lib:
            return 0.0
        lk = int(p_lib_kidx[pi])
        if lk < 0 or p_ck[pi][:14] in hidden_keys or p_ik[pi][:14] in hidden_keys:
            return 0.0
        v = ps_memo.get(lk, -1.0)
        if v < 0.0:
            v = _ps_modcos_one_parent(q_entries, lk, assets)
            ps_memo[lk] = v
        return v

    # 1. E2: Tiered 1-step enumeration across clean Tier-0 + Tier-1 parents ONLY
    for di, dm in enumerate(delta_masses_use.tolist()):
        target_p = mq - dm
        if target_p < 30.0:
            continue
        lo_m = target_p - mq * PPM_LO * 1e-6
        hi_m = target_p + mq * PPM_HI * 1e-6
        a = int(np.searchsorted(p_mass, lo_m, side="left"))
        b = int(np.searchsorted(p_mass, hi_m, side="right"))
        if b <= a:
            continue
        rxn_idxs = delta_rxn_idxs_use[di]
        dvec = delta_vecs_use[di]

        for pi in range(a, b):
            tier = int(p_tier[pi]) if p_tier is not None else 0
            if use_u2 and tier > 1:
                continue
            if pi not in mol_cache:
                m_rd = Chem.MolFromSmiles(p_smi[pi])
                if m_rd is None:
                    mol_cache[pi] = None
                else:
                    pv = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
                    mol_cache[pi] = (m_rd, pv)
            cached = mol_cache[pi]
            if cached is None:
                continue
            m_rd, pv = cached
            target_counts = pv + dvec
            if (target_counts < 0).any() or (target_counts > rules.KEY_MAX).any():
                continue
            tfk = int(rules.pack_keys(target_counts[None, :])[0])
            mass_err_ppm = float(((float(p_mass[pi]) + dm) - mq) / mq * 1e6)

            ps_val = _get_ps(pi) if tier == 0 else 0.0
            is_coco = bool(p_coco[pi])
            is_lib = bool(p_lib[pi])
            par_ck = p_ck[pi]

            for ri in rxn_idxs:
                rxn = rxns_use[ri]
                lo_val = float(rxn_lo_use[ri])
                max_p = int(rxn_max_prods[ri]) if rxn_max_prods is not None else MAX_PRODUCTS_PER_PARENT
                prods = VNG.apply_reaction_to_mol(m_rd, rxn, target_counts, max_products=max_p)
                if not prods:
                    continue
                hit_vng67 = bool(rxn_is_vng67[ri]) if rxn_is_vng67 is not None else True
                for smi_out in prods:
                    rec = prod_map.get(smi_out)
                    if rec is None:
                        prod_map[smi_out] = {
                            "mol_idx": mi,
                            "smiles": smi_out,
                            "formula_key": tfk,
                            "mass_err_ppm": mass_err_ppm,
                            "parents_t0": {par_ck} if tier == 0 else set(),
                            "parents_t1": {par_ck} if tier != 0 else set(),
                            "best_logodds": lo_val,
                            "ps_modcos": ps_val,
                            "any_coco": is_coco,
                            "any_lib": is_lib,
                            "any_vng67": hit_vng67,
                            "best_rxn": rxn.name,
                            "best_parent_comp_key": par_ck,
                        }
                    else:
                        if tier == 0:
                            rec["parents_t0"].add(par_ck)
                        else:
                            rec["parents_t1"].add(par_ck)
                        if hit_vng67:
                            rec["any_vng67"] = True
                        if lo_val > rec["best_logodds"]:
                            rec["best_logodds"] = lo_val
                            rec["best_rxn"] = rxn.name
                        if ps_val > rec["ps_modcos"]:
                            rec["ps_modcos"] = ps_val
                            rec["best_parent_comp_key"] = par_ck
                        if is_coco:
                            rec["any_coco"] = True
                        if is_lib:
                            rec["any_lib"] = True

    e2_rows: list[dict[str, Any]] = []
    for rec in prod_map.values():
        nt0 = len(rec.pop("parents_t0"))
        nt1 = len(rec.pop("parents_t1"))
        rec["n_par_t0"] = nt0
        rec["n_par_t1"] = nt1
        rec["n_par"] = nt0 + nt1
        e2_rows.append(rec)

    # 2. E3 Phase-A: Screen Tier-0 library (`ps_modcos >= 0.30`) & collect in-window COCONUT parents
    e3_lib_selected: list[tuple[int, int, float]] = []
    e3_coco_in_win: list[tuple[int, int]] = []
    if cascades:
        dm_lo = mq * PPM_LO * 1e-6
        dm_hi = mq * PPM_HI * 1e-6
        for c in cascades:
            cid = int(c["cid"])
            dm = float(c["delta_mass"])
            dvec = c["delta"]
            target_p = mq - dm
            if target_p < 30.0:
                continue
            a = int(np.searchsorted(p_mass, target_p - dm_lo, side="left"))
            b = int(np.searchsorted(p_mass, target_p + dm_hi, side="right"))
            if b <= a:
                continue
            lib_cands: list[tuple[float, int]] = []
            for pi in range(a, b):
                if p_tier is not None and int(p_tier[pi]) != 0:
                    continue
                lk = int(p_lib_kidx[pi])
                is_coco = bool(p_coco[pi])
                if (lk < 0 or not allow_lib) and not is_coco:
                    continue
                pc = rules.unpack_keys(np.array([int(p_fk[pi])], dtype=np.uint64))[0].astype(np.int64)
                tc = pc + dvec
                if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                    continue
                if not rules.valid(tc.reshape(1, -1))[0]:
                    continue
                if allow_lib and lk >= 0:
                    ps_v = _get_ps(pi)
                    if ps_v >= E3_MIN_PS_LIB:
                        lib_cands.append((ps_v, pi))
                if is_coco:
                    e3_coco_in_win.append((cid, pi))
            if lib_cands:
                lib_cands.sort(key=lambda x: (-x[0], x[1]))
                for ps_v, pi in lib_cands[:E3_K_LIB_PER_DELTA]:
                    e3_lib_selected.append((cid, pi, ps_v))

    return e2_rows, e3_lib_selected, e3_coco_in_win


def _apply_2step_cascade(
    pmol: Any,
    pc: np.ndarray,
    r1_idx: int,
    r2_idx: int,
    target_counts: np.ndarray,
) -> list[str]:
    from rdkit import Chem

    r1 = RXNS[r1_idx]
    r2 = RXNS[r2_idx]
    c1 = pc + np.asarray(r1.delta, dtype=np.int64)
    if (c1 < 0).any() or (c1 > rules.KEY_MAX).any():
        return []
    if not rules.valid(c1.reshape(1, -1))[0]:
        return []
    prods1 = VNG.apply_reaction_to_mol(pmol, r1, c1, max_products=E3_MAX_STEP1)
    if not prods1:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for s1 in prods1:
        m1 = Chem.MolFromSmiles(s1)
        if m1 is None:
            continue
        prods2 = VNG.apply_reaction_to_mol(m1, r2, target_counts, max_products=E3_MAX_STEP2)
        for s2 in prods2:
            if s2 not in seen:
                seen.add(s2)
                out.append(s2)
                if len(out) >= E3_MAX_TOTAL:
                    return out
    return out


def _enumerate_e3_2step_for_mol(
    mi: int,
    mq: float,
    ptasks: Sequence[tuple[int, int, float]],
    assets: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Execute pruned 2-step SMIRKS cascades for one molecule (`ptasks` = `[(cid, pidx, ps_val)]`)."""
    if not ptasks:
        return {}
    p_mass = assets["p_mass"]
    p_fk = assets["p_fk"]
    p_ck = assets["p_ck"]
    p_smi = assets["p_smi"]
    cascades = assets["cascades_2step"]

    mol_cache: dict[int, Any] = {}
    cnt_cache: dict[int, np.ndarray] = {}
    agg: dict[str, dict[str, Any]] = {}

    for cid, pidx, ps_val in ptasks:
        c = cascades[cid]
        dvec = c["delta"]
        dm = float(c["delta_mass"])
        pmol = mol_cache.get(pidx)
        if pmol is None and pidx not in mol_cache:
            pmol = VNG._prepare_parent_mol(p_smi[pidx])
            mol_cache[pidx] = pmol
        if pmol is None:
            continue
        pc = cnt_cache.get(pidx)
        if pc is None:
            pc = rules.unpack_keys(np.array([int(p_fk[pidx])], dtype=np.uint64))[0].astype(np.int64)
            cnt_cache[pidx] = pc
        tc = pc + dvec
        if (tc < 0).any() or (tc > rules.KEY_MAX).any():
            continue
        tc_key = int(rules.pack_keys(tc.reshape(1, -1))[0])
        prod_ppm = float((float(p_mass[pidx]) + dm - mq) / mq * 1e6)
        par_ck = p_ck[pidx]

        for r1_idx, r2_idx, lo_val in c["pairs"]:
            prods = _apply_2step_cascade(pmol, pc, r1_idx, r2_idx, tc)
            if not prods:
                continue
            for smi_out in prods:
                rec = agg.get(smi_out)
                if rec is None:
                    agg[smi_out] = {
                        "mol_idx": mi,
                        "smiles": smi_out,
                        "formula_key": tc_key,
                        "mass_err_ppm": prod_ppm,
                        "parents_e3": {par_ck},
                        "ps_2step": float(ps_val),
                        "lo_2step": float(lo_val),
                    }
                else:
                    rec["parents_e3"].add(par_ck)
                    if ps_val > rec["ps_2step"]:
                        rec["ps_2step"] = float(ps_val)
                    if lo_val > rec["lo_2step"]:
                        rec["lo_2step"] = float(lo_val)

    for rec in agg.values():
        rec["n_par_e3"] = len(rec.pop("parents_e3"))
    return agg


def _mp_enum_v2_worker(
    task: tuple[Any, ...],
) -> tuple[int, list[dict[str, Any]], list[tuple[int, int, float]], list[tuple[int, int]], bool]:
    if len(task) == 5:
        mi, mq, q_entries, hidden_keys, task_use_u2 = task
        use_u2_eff = bool(task_use_u2)
    else:
        mi, mq, q_entries, hidden_keys = task
        use_u2_eff = bool(_MP_USE_U2)
    assert _MP_ASSETS is not None
    try:
        e2_rows, e3_lib, e3_coco = _enumerate_v2_e2_and_e3_screen_one_mol(
            mi, mq, q_entries, _MP_ALLOW_LIB, hidden_keys, _MP_ASSETS, use_u2=use_u2_eff
        )
        return mi, e2_rows, e3_lib, e3_coco, False
    except Exception:
        return mi, [], [], [], True


def enumerate_v2_eligible_molecules(
    eligible_mols: Sequence[int],
    blind_mq: Mapping[int, float],
    q_cons: Mapping[int, list[tuple[int, float, np.ndarray, np.ndarray]]],
    allow_lib: bool,
    hidden_by_mi: Mapping[int, frozenset[str]],
    assets: Mapping[str, Any],
    *,
    workers: int = 1,
    errors_out: list[int] | None = None,
    enum_pool: Any | None = None,
    use_u2: bool = False,
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[tuple[int, int, float]]], dict[int, list[tuple[int, int]]]]:
    """Run v2 / v2+U2 E2 (1-step tiered) + E3 Phase-A (2-step screen) across eligible molecules (spawn-only)."""
    tasks = [
        (int(mi), float(blind_mq[int(mi)]), q_cons.get(int(mi), []), hidden_by_mi.get(int(mi), frozenset()), bool(use_u2))
        for mi in eligible_mols
        if int(mi) in blind_mq
    ]
    e2_by_mol: dict[int, list[dict[str, Any]]] = {}
    e3_lib_by_mol: dict[int, list[tuple[int, int, float]]] = {}
    e3_coco_by_mol: dict[int, list[tuple[int, int]]] = {}
    if not tasks:
        return e2_by_mol, e3_lib_by_mol, e3_coco_by_mol

    if enum_pool is not None:
        try:
            for mi_r, e2_r, e3_l, e3_c, had_err in enum_pool.map(_mp_enum_v2_worker, tasks, chunksize=1):
                if had_err:
                    if errors_out is not None:
                        errors_out.append(int(mi_r))
                else:
                    e2_by_mol[int(mi_r)] = e2_r
                    if e3_l:
                        e3_lib_by_mol[int(mi_r)] = e3_l
                    if e3_c:
                        e3_coco_by_mol[int(mi_r)] = e3_c
            return e2_by_mol, e3_lib_by_mol, e3_coco_by_mol
        except Exception:
            e2_by_mol.clear()
            e3_lib_by_mol.clear()
            e3_coco_by_mol.clear()

    n_w = min(max(1, int(workers)), len(tasks))
    asset_dir = assets.get("dir") if isinstance(assets, Mapping) else None
    if n_w > 1 and len(tasks) >= 16 and _can_spawn() and asset_dir and Path(str(asset_dir)).is_dir():
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(n_w, initializer=_init_spawn_enum_worker, initargs=(str(asset_dir), bool(allow_lib), bool(use_u2))) as pool:
                for mi_r, e2_r, e3_l, e3_c, had_err in pool.map(_mp_enum_v2_worker, tasks, chunksize=1):
                    if had_err:
                        if errors_out is not None:
                            errors_out.append(int(mi_r))
                    else:
                        e2_by_mol[int(mi_r)] = e2_r
                        if e3_l:
                            e3_lib_by_mol[int(mi_r)] = e3_l
                        if e3_c:
                            e3_coco_by_mol[int(mi_r)] = e3_c
            return e2_by_mol, e3_lib_by_mol, e3_coco_by_mol
        except Exception:
            e2_by_mol.clear()
            e3_lib_by_mol.clear()
            e3_coco_by_mol.clear()

    for mi, mq, qe, hk, _u2 in tasks:
        try:
            e2_r, e3_l, e3_c = _enumerate_v2_e2_and_e3_screen_one_mol(
                mi, mq, qe, allow_lib, hk, assets, use_u2=use_u2
            )
            e2_by_mol[mi] = e2_r
            if e3_l:
                e3_lib_by_mol[mi] = e3_l
            if e3_c:
                e3_coco_by_mol[mi] = e3_c
        except Exception:
            if errors_out is not None:
                errors_out.append(int(mi))
    return e2_by_mol, e3_lib_by_mol, e3_coco_by_mol


def _merge_v2_chunk_candidates(
    chunk_mols: Sequence[int],
    e2_by_mol: Mapping[int, Sequence[dict[str, Any]]],
    e1_by_mol: Mapping[int, Mapping[str, dict[str, Any]]],
    e3_by_mol: Mapping[int, Mapping[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Merge E2 (tiered 1-step) + E1 (blind Batch-NB) + E3 (2-step cascades) per `(mol, smiles)`."""
    merged_all: list[dict[str, Any]] = []
    n_e1_raw = 0
    n_e3_raw = 0
    for mi in chunk_mols:
        by_smi: dict[str, dict[str, Any]] = {}
        for r2 in e2_by_mol.get(mi, ()):
            s = str(r2["smiles"])
            by_smi[s] = {
                "mol_idx": mi,
                "smiles": s,
                "formula_key": int(r2["formula_key"]),
                "mass_err_ppm": float(r2["mass_err_ppm"]),
                "n_par_t0": int(r2["n_par_t0"]),
                "n_par_t1": int(r2["n_par_t1"]),
                "ps_modcos": float(r2["ps_modcos"]),
                "best_logodds": float(r2["best_logodds"]),
                "n_par_e1": 0,
                "batch_ps_modcos": 0.0,
                "n_par_e3": 0,
                "ps_2step": 0.0,
                "lo_2step": -10.0,
                "any_coco": bool(r2.get("any_coco", False)),
                "any_lib": bool(r2.get("any_lib", False)),
                "any_vng67": bool(r2.get("any_vng67", True)),
                "best_rxn": str(r2.get("best_rxn", "")),
                "best_parent_comp_key": str(r2.get("best_parent_comp_key", "")),
            }
        e1_m = e1_by_mol.get(mi)
        if e1_m:
            n_e1_raw += len(e1_m)
            for s, r1 in e1_m.items():
                rec = by_smi.get(s)
                if rec is None:
                    by_smi[s] = {
                        "mol_idx": mi,
                        "smiles": s,
                        "formula_key": int(r1["formula_key"]),
                        "mass_err_ppm": float(r1["mass_err_ppm"]),
                        "n_par_t0": 0,
                        "n_par_t1": 0,
                        "ps_modcos": 0.0,
                        "best_logodds": float(r1["best_lo_e1"]),
                        "n_par_e1": int(r1["n_par_e1"]),
                        "batch_ps_modcos": float(r1["batch_ps_modcos"]),
                        "n_par_e3": 0,
                        "ps_2step": 0.0,
                        "lo_2step": -10.0,
                        "any_coco": False,
                        "any_lib": False,
                        "any_vng67": True,
                        "best_rxn": str(r1.get("best_rxn", "")),
                        "best_parent_comp_key": "",
                    }
                else:
                    rec["n_par_e1"] = int(r1["n_par_e1"])
                    rec["batch_ps_modcos"] = float(r1["batch_ps_modcos"])
                    rec["any_vng67"] = True
                    if float(r1["best_lo_e1"]) > rec["best_logodds"]:
                        rec["best_logodds"] = float(r1["best_lo_e1"])
                        rec["best_rxn"] = str(r1.get("best_rxn", ""))
        e3_m = e3_by_mol.get(mi)
        if e3_m:
            n_e3_raw += len(e3_m)
            for s, r3 in e3_m.items():
                rec = by_smi.get(s)
                if rec is None:
                    by_smi[s] = {
                        "mol_idx": mi,
                        "smiles": s,
                        "formula_key": int(r3["formula_key"]),
                        "mass_err_ppm": float(r3["mass_err_ppm"]),
                        "n_par_t0": 0,
                        "n_par_t1": 0,
                        "ps_modcos": 0.0,
                        "best_logodds": -10.0,
                        "n_par_e1": 0,
                        "batch_ps_modcos": 0.0,
                        "n_par_e3": int(r3["n_par_e3"]),
                        "ps_2step": float(r3["ps_2step"]),
                        "lo_2step": float(r3["lo_2step"]),
                        "any_coco": False,
                        "any_lib": False,
                        "any_vng67": False,
                        "best_rxn": "2step_cascade",
                        "best_parent_comp_key": "",
                    }
                else:
                    rec["n_par_e3"] = int(r3["n_par_e3"])
                    rec["ps_2step"] = float(r3["ps_2step"])
                    rec["lo_2step"] = float(r3["lo_2step"])
        for rec in by_smi.values():
            rec["n_par"] = int(rec["n_par_t0"] + rec["n_par_t1"] + rec["n_par_e1"] + rec["n_par_e3"])
            merged_all.append(rec)
    return merged_all, n_e1_raw, n_e3_raw


def combine_stage1_ens4_cosines(
    raw_ens4_ckpt: np.ndarray,
    row_mol: np.ndarray,
    *,
    mode: str = "zscore_mean",
) -> np.ndarray:
    """Combine multi-checkpoint Stage-1 `ens4` cosines via `scorers.combine_checkpoint_cosines`.

    Matches `step3_enumerate_and_score.py` (`mode="zscore_mean"`) bit-for-bit on finite rows and
    honors the 1.25x checkpoint spread-calibration rule; handles rare partial per-checkpoint NaNs
    cleanly by imputing missing entries with that checkpoint's per-molecule finite mean.
    """
    arr = np.asarray(raw_ens4_ckpt, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros(0 if arr.ndim < 2 else arr.shape[1], dtype=np.float64)
    n_ck, n_rows = arr.shape
    if n_ck == 1:
        return arr[0].copy()
    eff_mode = scorers.check_ranker_combine(str(mode or "zscore_mean"))
    fin_mat = np.isfinite(arr)
    all_fin = fin_mat.all(axis=0)
    any_fin = fin_mat.any(axis=0)
    partial = any_fin & (~all_fin)
    if partial.any():
        filled = arr.copy()
        rm = np.asarray(row_mol, dtype=np.int64)
        for ci in range(n_ck):
            miss_ci = partial & (~fin_mat[ci])
            if not miss_ci.any():
                continue
            for m_id in np.unique(rm[miss_ci]):
                m_mask = rm == m_id
                ok_vals = arr[ci, m_mask & fin_mat[ci]]
                fill_v = float(np.mean(ok_vals)) if len(ok_vals) > 0 else 0.0
                filled[ci, m_mask & miss_ci] = fill_v
        parts = [filled[ci] for ci in range(n_ck)]
    else:
        parts = [arr[ci] for ci in range(n_ck)]
    return scorers.combine_checkpoint_cosines(parts, np.asarray(row_mol, dtype=np.int64), mode=eff_mode)


def assign_monotonic_inserted_scores(emitted_m: list[dict[str, Any]]) -> None:
    """Interpolate monotonic display `score` on inserted `mass_vnp` rows between adjacent DB scores.

    Preserves raw common-channel neural verifier score in `spectral` while guaranteeing `score`
    is non-increasing with `rank` (`emitted_m[r]["score"] >= emitted_m[r + 1]["score"]`) for all
    downstream consumers.
    """
    n = len(emitted_m)
    i = 0
    while i < n:
        if str(emitted_m[i].get("source")) != MASS_VNP_SOURCE:
            i += 1
            continue
        j = i
        while j + 1 < n and str(emitted_m[j + 1].get("source")) == MASS_VNP_SOURCE:
            j += 1
        m = j - i + 1
        if i > 0:
            # Rank 1 is a DB row (KEEP1 lock), interpolate strictly between adjacent DB scores
            s_hi = float(emitted_m[i - 1]["score"])
            if j + 1 < n:
                s_lo = float(emitted_m[j + 1]["score"])
            else:
                s_lo = s_hi - 0.1 * float(m)
            if not math.isfinite(s_hi):
                s_hi = float(emitted_m[i].get("spectral", 0.0))
            if not math.isfinite(s_lo):
                s_lo = s_hi - 0.1 * float(m)
            if s_hi > s_lo:
                step = (s_hi - s_lo) / float(m + 1)
                for k in range(m):
                    emitted_m[i + k]["score"] = float(s_hi - float(k + 1) * step)
            else:
                for k in range(m):
                    emitted_m[i + k]["score"] = float(s_hi)
        else:
            # Calibrated Rank-1 insertion (`v2_cal_r1_*`): guarantee score strictly >= Rank-(m+1) DB score
            s_raw = float(emitted_m[0]["score"])
            s_lo = float(emitted_m[j + 1]["score"]) if j + 1 < n else float("nan")
            if not math.isfinite(s_raw):
                s_raw = float(emitted_m[0].get("spectral", 0.0))
            if math.isfinite(s_lo):
                base_top = max(s_raw, s_lo + 0.1 * float(m))
                step = (base_top - s_lo) / float(m + 1)
                for k in range(m):
                    emitted_m[k]["score"] = float(base_top - float(k) * step)
            else:
                for k in range(m):
                    emitted_m[k]["score"] = float(s_raw - 0.1 * float(k))
        i = j + 1


# ---------------------------------------------------------------------------
# Exact DB-Anchor Construction & Virtual Alignment (`comb_v2_fiora` Scale)
# ---------------------------------------------------------------------------

def build_runtime_db_anchors(
    *,
    combiner_v2_cfg: Mapping[str, Any],
    mol: np.ndarray,
    short: np.ndarray,
    keys_all: Sequence[str],
    n_mol: int,
    spec: Mapping[str, Any],
    per_ckpt_cos: Mapping[str, Any] | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fiora_v2_short: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    cv2_new_sp_short: np.ndarray,
    fiora_alpha: float = 0.14,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, float]]]:
    """Compute exact per-molecule DB shortlist `comb_v2_fiora` anchors + `key -> sp_cv2_fiora` LUTs
    from already-computed stage arrays (bit-exact identity with `spectral_combiner_v2.apply_combiner`)."""
    short = np.asarray(short, dtype=np.int64)
    mol = np.asarray(mol, dtype=np.int64)
    n_sl = len(short)
    regimes = scv2.molecule_regimes_from_spectra(spec, n_mol)

    # 1. Ranker per-checkpoint stats computed on ALL candidates `mol` (exact match to scorers.combine_checkpoint_cosines!)
    rk_ordered = list(per_ckpt_cos["__ordered__"]) if (per_ckpt_cos and "__ordered__" in per_ckpt_cos) else None
    n_ck = len(rk_ordered) if rk_ordered is not None else 0
    rk_stats_by_mol: dict[int, dict[str, Any]] = {}
    if rk_ordered is not None and n_ck >= 2:
        stacked = np.stack([np.asarray(p, dtype=np.float64) for p in rk_ordered], axis=0)
        arith = np.mean(stacked, axis=0)
        ord_all = np.argsort(mol, kind="mergesort")
        m_all = mol[ord_all]
        st_all = np.searchsorted(m_all, np.arange(n_mol))
        en_all = np.r_[st_all[1:], len(m_all)]
        for mi in range(n_mol):
            rows_m = ord_all[int(st_all[mi]) : int(en_all[mi])]
            am = arith[rows_m]
            fin = np.isfinite(am)
            if int(fin.sum()) >= 2:
                sub_r = rows_m[fin]
                b_mean = float(np.mean(am[fin]))
                b_std = float(np.std(am[fin]))
                k_means = [float(np.mean(stacked[k, sub_r])) for k in range(n_ck)]
                k_stds = [float(np.std(stacked[k, sub_r])) for k in range(n_ck)]
                z_sum = np.zeros(len(sub_r), dtype=np.float64)
                n_act = 0
                for k in range(n_ck):
                    if k_stds[k] > 1e-12:
                        z_sum += (stacked[k, sub_r] - k_means[k]) / k_stds[k]
                        n_act += 1
                z_avg = z_sum / max(1, n_act)
                rk_stats_by_mol[mi] = {
                    "rk_b_mean": b_mean, "rk_b_std": b_std,
                    "rk_k_means": k_means, "rk_k_stds": k_stds,
                    "rk_z_mean": float(np.mean(z_avg)), "rk_z_std": float(np.std(z_avg)),
                }
            else:
                rk_stats_by_mol[mi] = {
                    "rk_b_mean": 0.0, "rk_b_std": 0.0,
                    "rk_k_means": [0.0] * n_ck, "rk_k_stds": [0.0] * n_ck,
                    "rk_z_mean": 0.0, "rk_z_std": 0.0,
                }
    else:
        for mi in range(n_mol):
            rk_stats_by_mol[mi] = {
                "rk_b_mean": 0.0, "rk_b_std": 0.0,
                "rk_k_means": [], "rk_k_stds": [],
                "rk_z_mean": 0.0, "rk_z_std": 0.0,
            }

    # 2. Shortlist channel arrays matching apply_combiner_v2_and_aprior
    rk_sl = np.asarray(raw_ranker_cos_before_flare[short], dtype=np.float64) if raw_ranker_cos_before_flare is not None else np.full(n_sl, np.nan)
    g2_sl = np.asarray(raw_glacier_before_iceberg[short], dtype=np.float64) if raw_glacier_before_iceberg is not None else np.full(n_sl, np.nan)
    fi_sl = np.asarray(raw_fiora_v2_short, dtype=np.float64) if raw_fiora_v2_short is not None else np.full(n_sl, np.nan)
    f1_sl = np.asarray(raw_fl_v1_short, dtype=np.float64) if raw_fl_v1_short is not None else np.full(n_sl, np.nan)
    f2_sl = np.asarray(raw_fl_v2_short, dtype=np.float64) if raw_fl_v2_short is not None else np.full(n_sl, np.nan)
    ic_sl = np.asarray(raw_ice_short, dtype=np.float64) if raw_ice_short is not None else np.full(n_sl, np.nan)
    sp_sl = np.asarray(cv2_new_sp_short, dtype=np.float64)

    # Blend FIORA into GLACIER slot identically to fusion.apply_combiner_v2_and_aprior
    if raw_fiora_v2_short is not None and fiora_alpha > 0.0:
        from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
        g_full = np.full(len(mol), np.nan, dtype=np.float64)
        f_full = np.full(len(mol), np.nan, dtype=np.float64)
        g_full[short] = g2_sl
        f_full[short] = fi_sl
        blended_g, _ = blend_fiora_into_glacier_slot(g_full, f_full, mol, short, n_mol, fiora_alpha, fill_na_k=True)
        g2_fiora_sl = blended_g[short]
    else:
        g2_fiora_sl = g2_sl

    gl_eff = scv2.prepare_glacier_with_backfill(
        g2_fiora_sl,
        ic_sl,
        backfill=bool(combiner_v2_cfg.get("iceberg_backfill_into_glacier", False)),
        backfill_scale=float(combiner_v2_cfg.get("iceberg_backfill_scale", 1.0)),
    )
    channels = list(combiner_v2_cfg["channels"])
    scales = combiner_v2_cfg["channel_scales"]
    corr = np.asarray(combiner_v2_cfg["channel_corr"], dtype=np.float64)
    ch_arrays = {
        "ranker": rk_sl,
        "glacier": gl_eff,
        "flare_v1": f1_sl,
        "flare_v2": f2_sl,
    }

    s_mol = mol[short]
    ord_sl = np.argsort(s_mol, kind="mergesort")
    m_sl = s_mol[ord_sl]
    st_sl = np.searchsorted(m_sl, np.arange(n_mol))
    en_sl = np.r_[st_sl[1:], len(m_sl)]

    anchors: dict[int, dict[str, Any]] = {}
    key_to_cv2: dict[int, dict[str, float]] = {}

    for mi in range(n_mol):
        a, b = int(st_sl[mi]), int(en_sl[mi])
        if b <= a:
            continue
        pos = ord_sl[a:b]
        kmap: dict[str, float] = {}
        kmap_g2: dict[str, float] = {}
        kmap_fi: dict[str, float] = {}
        for p_idx in pos.tolist():
            ks = str(keys_all[int(short[p_idx])])
            sv = float(sp_sl[p_idx])
            if ks not in kmap or (math.isfinite(sv) and sv > kmap[ks]):
                kmap[ks] = sv
                kmap_g2[ks] = float(g2_sl[p_idx])
                kmap_fi[ks] = float(fi_sl[p_idx])
        key_to_cv2[mi] = kmap

        # Forward-slot GLACIER + FIORA anchor stats
        gv = g2_sl[pos]
        fv = fi_sl[pos]
        g_fin = np.isfinite(gv)
        f_fin = np.isfinite(fv)
        if (
            fiora_alpha > 0.0
            and int(f_fin.sum()) >= 2
            and float(np.nanstd(fv)) > 1e-12
            and int(g_fin.sum()) >= 2
            and float(np.nanstd(gv)) > 1e-12
        ):
            g_min = float(np.nanmin(gv[g_fin]))
            f_min = float(np.nanmin(fv[f_fin]))
            g_fill = np.where(g_fin, gv, g_min)
            f_fill = np.where(f_fin, fv, f_min)
            g_mu, g_sd = float(np.mean(g_fill)), float(np.std(g_fill))
            f_mu, f_sd = float(np.mean(f_fill)), float(np.std(f_fill))
            zg = (g_fill - g_mu) / g_sd if g_sd > 1e-12 else np.zeros_like(g_fill)
            zf = (f_fill - f_mu) / f_sd if f_sd > 1e-12 else np.zeros_like(f_fill)
            comb = (1.0 - fiora_alpha) * zg + fiora_alpha * zf
            c_mu, c_sd = float(np.mean(comb)), float(np.std(comb))
            gf_info = {
                "gf_mode": "blended" if c_sd > 1e-12 else "glacier_only",
                "g_min": g_min, "f_min": f_min,
                "g_mu": g_mu, "g_sd": g_sd,
                "f_mu": f_mu, "f_sd": f_sd,
                "g_mu_raw": float(np.nanmean(gv)), "g_sd_raw": float(np.nanstd(gv)),
                "c_mu": c_mu, "c_sd": c_sd,
            }
        elif fiora_alpha > 0.0 and int(f_fin.sum()) >= 2 and float(np.nanstd(fv)) > 1e-12 and int(g_fin.sum()) < 2:
            gf_info = {"gf_mode": "backfill"}
        else:
            gf_info = {"gf_mode": "glacier_only"}

        # Combiner v2 regime renorm + shift offset
        reg = str(regimes[mi])
        rw = combiner_v2_cfg["regime_weights"][reg]
        mol_has: dict[str, bool] = {}
        ch_min: dict[str, float] = {}
        w_full = np.array([float(rw[c]) for c in channels], dtype=np.float64)
        w_act = np.zeros(len(channels), dtype=np.float64)
        for ci, ch in enumerate(channels):
            vals_c = ch_arrays[ch][pos] if ch in ch_arrays else np.full(len(pos), np.nan)
            ok_c = np.isfinite(vals_c)
            mol_has[ch] = bool(ok_c.any())
            ch_min[ch] = float(np.min(vals_c[ok_c])) if ok_c.any() else 0.0
            if mol_has[ch] and w_full[ci] > 0.0:
                w_act[ci] = w_full[ci]
        eff_renorm = float(combiner_v2_cfg["regime_renorm"][reg])
        if (w_full > 0.0).any() and ((w_full > 0.0) & (w_act == 0.0)).any():
            v_f = float(w_full @ corr @ w_full)
            v_a = float(w_act @ corr @ w_act)
            if v_f > 1e-12 and v_a > 1e-12:
                eff_renorm *= min(max(math.sqrt(v_f / v_a), 0.5), 3.0)

        raw_m = np.zeros(len(pos), dtype=np.float64)
        for ci, ch in enumerate(channels):
            if not mol_has[ch] or ch not in ch_arrays:
                continue
            vals_c = np.where(np.isfinite(ch_arrays[ch][pos]), ch_arrays[ch][pos], ch_min[ch])
            raw_m += (vals_c / float(scales[ch])) * float(rw[ch]) * eff_renorm
        comb_shift = float(np.mean(sp_sl[pos]) - np.mean(raw_m))

        anchors[mi] = {
            "regime": reg,
            **rk_stats_by_mol[mi],
            **gf_info,
            "mol_has": mol_has,
            "ch_min": ch_min,
            "eff_renorm": eff_renorm,
            "comb_shift": comb_shift,
            "key_to_g2": kmap_g2,
            "key_to_fiora": kmap_fi,
        }

    return anchors, key_to_cv2


def align_single_virtual_to_db_anchor(
    rk_parts: Sequence[float],
    g2_val: float,
    fiora_val: float,
    f1_val: float,
    f2_val: float,
    anchor: Mapping[str, Any],
    cv2_cfg: Mapping[str, Any],
    fiora_alpha: float = 0.14,
) -> float:
    """Map one virtual candidate's raw channels onto the exact DB shortlist `sp_cv2_fiora` scale."""
    rk_arr = np.asarray(rk_parts, dtype=np.float64)
    if len(rk_arr) > 0 and np.all(np.isfinite(rk_arr)):
        if anchor["rk_b_std"] > 1e-12 and anchor["rk_z_std"] > 1e-12 and len(anchor["rk_k_stds"]) == len(rk_arr):
            z_sum = 0.0
            n_act = 0
            for k in range(len(rk_arr)):
                ks = float(anchor["rk_k_stds"][k])
                if ks > 1e-12:
                    z_sum += (float(rk_arr[k]) - float(anchor["rk_k_means"][k])) / ks
                    n_act += 1
            if n_act > 0:
                z_avg = z_sum / n_act
                rk_mapped = float(anchor["rk_b_mean"]) + (z_avg - float(anchor["rk_z_mean"])) * (
                    float(anchor["rk_b_std"]) / float(anchor["rk_z_std"])
                )
            else:
                rk_mapped = float(np.mean(rk_arr))
        else:
            rk_mapped = float(np.mean(rk_arr))
    elif len(rk_arr) > 0 and np.any(np.isfinite(rk_arr)):
        rk_mapped = float(np.nanmean(rk_arr))
    else:
        rk_mapped = float("nan")

    g_ok = math.isfinite(g2_val)
    f_ok = math.isfinite(fiora_val)
    if anchor["gf_mode"] == "blended":
        g_in = float(g2_val) if g_ok else float(anchor["g_min"])
        f_in = float(fiora_val) if f_ok else float(anchor["f_min"])
        zg = (g_in - float(anchor["g_mu"])) / float(anchor["g_sd"]) if anchor["g_sd"] > 1e-12 else 0.0
        zf = (f_in - float(anchor["f_mu"])) / float(anchor["f_sd"]) if anchor["f_sd"] > 1e-12 else 0.0
        comb = (1.0 - fiora_alpha) * zg + fiora_alpha * zf
        g2_fiora_mapped = float(anchor["g_mu_raw"]) + (comb - float(anchor["c_mu"])) * (
            float(anchor["g_sd_raw"]) / float(anchor["c_sd"])
        )
    elif anchor["gf_mode"] == "backfill":
        g2_fiora_mapped = float(fiora_val) if f_ok else float("nan")
    else:
        g2_fiora_mapped = float(g2_val) if g_ok else float("nan")

    channels = list(cv2_cfg["channels"])
    scales = cv2_cfg["channel_scales"]
    reg = str(anchor["regime"])
    rw = cv2_cfg["regime_weights"][reg]
    eff_renorm = float(anchor["eff_renorm"])
    val_map = {"ranker": rk_mapped, "glacier": g2_fiora_mapped, "flare_v1": float(f1_val), "flare_v2": float(f2_val)}

    raw_val = 0.0
    for ch in channels:
        if not anchor["mol_has"].get(ch, False) or ch not in val_map:
            continue
        v = val_map[ch]
        if not math.isfinite(v):
            v = float(anchor["ch_min"][ch])
        raw_val += (v / float(scales[ch])) * float(rw[ch]) * eff_renorm

    return float(raw_val + float(anchor["comb_shift"]))


# ---------------------------------------------------------------------------
# Strict KEEP1 (`H_top1 == 0.0000`) Tiered Margin-Gated Placement
# ---------------------------------------------------------------------------

def place_mass_vnp_keep1(
    db_top_keys: Sequence[str],
    db_top_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = DEFAULT_LIB_GATE,
    db_shortlist_keys: set[str] | frozenset[str] | None = None,
    score_key: str = "score_p2",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    k2: int = 2,
    tau2: float = 3.0,
    k3: int = 1,
    tau3: float = 3.0,
) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    """Strict KEEP1 (`H_top1 == 0.0000`) placement of novel `mass_vnp` candidates.

    Returns `(ordered_slots, info)` where each element of `ordered_slots` is either:
      - `("db", original_db_index)` for a retained DB candidate, or
      - `("vnp", virtual_cand_dict)` for an inserted novel virtual candidate.

    Hard invariants asserted unconditionally:
      - If `lib_max >= lib_gate`, returns DB list unchanged (`n_inserted == 0`, `lib_gated == True`).
      - Rank 1 (`ordered_slots[0]`) is ALWAYS `("db", 0)` (`H_top1 == 0.0000`).
      - Zero duplicate `comp_key`s in output; output length <= `top_k`.
      - Virtuals already in `db_top_keys` or `db_shortlist_keys` are strictly excluded.
    """
    base_keys = [str(k) for k in db_top_keys[:top_k]]
    n_db = len(base_keys)
    db_only: list[tuple[str, Any]] = [("db", i) for i in range(n_db)]
    if lib_max >= lib_gate or not virtual_cands or n_db == 0:
        return db_only, {
            "n_inserted": 0,
            "n_r2": 0,
            "n_r3": 0,
            "lib_gated": bool(lib_max >= lib_gate),
        }

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl |= set(db_shortlist_keys)

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return db_only, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    db_n = [float(db_top_neural[i]) if i < len(db_top_neural) else float("nan") for i in range(n_db)]
    before_slot: dict[int, list[Mapping[str, Any]]] = {}
    used_idx: set[int] = set()
    n_r2 = 0
    n_r3 = 0

    # Tier R2 (before original DB index 1 -> Rank 2): checks top-ranked elig[0] first!
    if k2 > 0 and n_db >= 2 and math.isfinite(db_n[1]):
        r2_ref = db_n[1]
        for vi, vc in enumerate(elig):
            if n_r2 >= k2:
                break
            vn = float(vc.get(neural_key, float("nan")))
            if math.isfinite(vn) and (vn - r2_ref) >= float(tau2):
                before_slot.setdefault(1, []).append(vc)
                used_idx.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                break

    # Tier R3 (before original DB index 2 -> Rank 3+)
    if k3 > 0 and n_db >= 3 and math.isfinite(db_n[2]):
        r3_ref = db_n[2]
        for vi, vc in enumerate(elig):
            if n_r3 >= k3:
                break
            if vi in used_idx:
                continue
            vn = float(vc.get(neural_key, float("nan")))
            if math.isfinite(vn) and (vn - r3_ref) >= float(tau3):
                before_slot.setdefault(2, []).append(vc)
                used_idx.add(vi)
                n_r3 += 1

    if not used_idx:
        return db_only, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    out: list[tuple[str, Any]] = []
    for i in range(n_db):
        if i > 0 and i in before_slot:
            for vc in before_slot[i]:
                out.append(("vnp", vc))
        out.append(("db", i))
        if len(out) >= top_k:
            break
    out = out[:top_k]

    # Unconditional hard invariants
    assert len(out) <= top_k
    assert out[0] == ("db", 0), "mass_vnp KEEP1 Rank-1 lock violated!"
    out_keys = [base_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in out]
    assert len(out_keys) == len(set(out_keys)), "Duplicate comp_key emitted by place_mass_vnp_keep1!"

    return out, {
        "n_inserted": n_r2 + n_r3,
        "n_r1": 0,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "lib_gated": False,
    }


def place_mass_vnp_cal_r1(
    db_top_keys: Sequence[str],
    db_top_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = DEFAULT_LIB_GATE,
    r1_lib_gate: float = 0.60,
    db_shortlist_keys: set[str] | frozenset[str] | None = None,
    score_key: str = "score_p2",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    tau1: float = 9.0,
    ps1_min: float = 0.0,
    k2: int = 2,
    tau2: float = 3.0,
    k3: int = 1,
    tau3: float = 3.0,
) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    """Calibrated Rank-1 placement with exact R2/R3 KEEP1 fallback (`v2_cal_r1_r2r3_t30_k25`).

    Places top virtual `v0` at Rank 1 ONLY when:
      - `lib_max < r1_lib_gate` (default `0.60`, unanimous 10/10 nested-OOF selection), AND
      - `s_neural_virt(v0) - db_top_neural[0] >= tau1` (default `9.0`), AND
      - `max(ps_modcos(v0), batch_ps_modcos(v0)) >= ps1_min` (default `0.0`).
    Otherwise delegates identically to `place_mass_vnp_keep1` (strict `H_top1 == 0.0000`).
    """
    base_keys = [str(k) for k in db_top_keys[:top_k]]
    n_db = len(base_keys)
    db_only: list[tuple[str, Any]] = [("db", i) for i in range(n_db)]
    if lib_max >= lib_gate or not virtual_cands or n_db == 0:
        return db_only, {
            "n_inserted": 0,
            "n_r1": 0,
            "n_r2": 0,
            "n_r3": 0,
            "lib_gated": bool(lib_max >= lib_gate),
        }

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl |= set(db_shortlist_keys)

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return db_only, {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "lib_gated": False}

    v0 = elig[0]
    v0_n = float(v0.get(neural_key, float("nan")))
    v0_ps = max(float(v0.get("ps_modcos", 0.0)), float(v0.get("batch_ps_modcos", 0.0)))
    d0 = float(db_top_neural[0]) if len(db_top_neural) >= 1 else float("nan")
    fire_r1 = (
        (float(lib_max) < float(r1_lib_gate))
        and math.isfinite(v0_n)
        and math.isfinite(d0)
        and ((v0_n - d0) >= float(tau1))
        and (v0_ps >= float(ps1_min))
    )
    if not fire_r1:
        return place_mass_vnp_keep1(
            db_top_keys,
            db_top_neural,
            elig,
            lib_max=lib_max,
            lib_gate=lib_gate,
            db_shortlist_keys=db_shortlist_keys,
            score_key=score_key,
            neural_key=neural_key,
            top_k=top_k,
            k2=k2,
            tau2=tau2,
            k3=k3,
            tau3=tau3,
        )

    v0_ck = str(v0["comp_key"])
    sub_excl = (set(db_shortlist_keys) | {v0_ck}) if db_shortlist_keys is not None else {v0_ck}
    if top_k <= 1:
        out: list[tuple[str, Any]] = [("vnp", v0)]
        sub_info = {"n_inserted": 0, "n_r2": 0, "n_r3": 0}
    else:
        sub_slots, sub_info = place_mass_vnp_keep1(
            db_top_keys,
            db_top_neural,
            elig[1:],
            lib_max=lib_max,
            lib_gate=lib_gate,
            db_shortlist_keys=sub_excl,
            score_key=score_key,
            neural_key=neural_key,
            top_k=top_k - 1,
            k2=max(0, k2 - 1),
            tau2=tau2,
            k3=k3,
            tau3=tau3,
        )
        out = [("vnp", v0)] + sub_slots
    out = out[:top_k]
    out_keys = [base_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in out]
    assert len(out) <= top_k
    assert len(out_keys) == len(set(out_keys)), "Duplicate comp_key emitted by place_mass_vnp_cal_r1!"
    return out, {
        "n_inserted": 1 + int(sub_info["n_inserted"]),
        "n_r1": 1,
        "n_r2": int(sub_info["n_r2"]),
        "n_r3": int(sub_info["n_r3"]),
        "lib_gated": False,
    }


def _compute_suffix_max_guarded(db_n: Sequence[float]) -> tuple[list[float], float]:
    """Compute monotone defensive envelope `d_suffix_max[i] = max_{m >= i, finite} db_n[m]` and global `dmax`.

    Preserves `NaN` on slots where `db_n[i]` itself is `NaN` (e.g., `deep_reach` novels at Ranks 4-10)
    so virtual candidates never cheaply displace non-DB generated candidates whose DB anchor is `NaN`.
    """
    n = len(db_n)
    if n == 0:
        return [], float("nan")
    suf = [float("-inf")] * n
    cur = float("-inf")
    for i in range(n - 1, -1, -1):
        v = float(db_n[i])
        if math.isfinite(v) and v > cur:
            cur = v
        suf[i] = cur
    dmax = cur if math.isfinite(cur) else float("nan")
    guarded = [
        suf[i] if (math.isfinite(float(db_n[i])) and math.isfinite(suf[i])) else float("nan")
        for i in range(n)
    ]
    return guarded, dmax


def _combine_matched_neural(
    base_val: float,
    g2_val: float,
    fiora_val: float,
    w_g2: float,
    w_fiora: float,
    *,
    g2_scale: float = 0.10,
    fiora_scale: float = 0.10,
) -> float:
    """Apply identical Tier-0 forward-model reinforcement (`t0_gf05`) to a DB or virtual neural anchor.

    Strictly preserves `NaN` when `base_val` is non-finite (protecting `deep_reach` novel slots),
    and skips any missing forward-model channel without imputing or distorting `base_val`.
    """
    v = float(base_val)
    if not math.isfinite(v):
        return float("nan")
    if w_g2 != 0.0:
        gv = float(g2_val)
        if math.isfinite(gv):
            v += float(w_g2) * (gv / max(float(g2_scale), 1e-12))
    if w_fiora != 0.0:
        fv = float(fiora_val)
        if math.isfinite(fv):
            v += float(w_fiora) * (fv / max(float(fiora_scale), 1e-12))
    return v


def place_mass_vnp_sufmax(
    db_top_keys: Sequence[str],
    db_top_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = DEFAULT_LIB_GATE,
    db_shortlist_keys: set[str] | frozenset[str] | None = None,
    score_key: str = "score_p2",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    delta_r2: float = 2.0,
    delta_tail: float = 0.5,
    k_max: int = 25,
    allow_rank1: bool = False,
    r1_ref: str = "dmax",
    tau1: float = 3.0,
    r1_lib_gate: float = 0.60,
    ps1_min: float = 0.0,
    db_top_g2: Sequence[float] | None = None,
    db_top_fiora: Sequence[float] | None = None,
    matched_g2_weight: float = 0.0,
    matched_fiora_weight: float = 0.0,
    matched_g2_scale: float = 0.10,
    matched_fiora_scale: float = 0.10,
    r1_gap_weight: float = 0.0,
    r1_gap_cap: float = 8.0,
    r1_npar_weight: float = 0.0,
) -> tuple[list[tuple[str, Any]], dict[str, Any]]:
    """Wave 26C / Wave 27A Monotone Suffix-Maximum Order-Preserving Two-Pointer Merge (`v2_u2_sufmax_*`, `v2_u2_c1_sufmax2_*`).

    Strictly preserves:
      - Exact relative order of DB candidates
      - Exact relative order of eligible virtual candidates (`score_p2` descending)
      - `NaN` protection on `db_top_neural[i]` slots (never displaces `deep_reach` novels cheaply)
      - Hard `KEEP1` Rank-1 lock (`assert out[0] == ("db", 0)`) whenever `allow_rank1` is False
      - Zero duplicate `comp_key`s in output; output length <= `top_k`
      - Exact no-op when `lib_max >= lib_gate` or `not virtual_cands`
      - Exact W26C bit-identity when `matched_g2_weight == matched_fiora_weight == r1_gap_weight == r1_npar_weight == 0.0`
    """
    base_keys = [str(k) for k in db_top_keys[:top_k]]
    n_db = len(base_keys)
    db_only: list[tuple[str, Any]] = [("db", i) for i in range(n_db)]
    if lib_max >= lib_gate or not virtual_cands or n_db == 0:
        return db_only, {
            "n_inserted": 0,
            "n_r1": 0,
            "n_r2": 0,
            "n_r3": 0,
            "n_tail": 0,
            "lib_gated": bool(lib_max >= lib_gate),
            "r1_gap_p2": None,
        }

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl |= set(db_shortlist_keys)

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return db_only, {
            "n_inserted": 0,
            "n_r1": 0,
            "n_r2": 0,
            "n_r3": 0,
            "n_tail": 0,
            "lib_gated": False,
            "r1_gap_p2": None,
        }

    v_pool = elig[: max(0, int(k_max))]
    if not v_pool:
        return db_only, {
            "n_inserted": 0,
            "n_r1": 0,
            "n_r2": 0,
            "n_r3": 0,
            "n_tail": 0,
            "lib_gated": False,
            "r1_gap_p2": None,
        }

    use_matched = (float(matched_g2_weight) != 0.0) or (float(matched_fiora_weight) != 0.0)
    if use_matched:
        db_n = [
            _combine_matched_neural(
                float(db_top_neural[i]) if i < len(db_top_neural) else float("nan"),
                float(db_top_g2[i]) if (db_top_g2 is not None and i < len(db_top_g2)) else float("nan"),
                float(db_top_fiora[i]) if (db_top_fiora is not None and i < len(db_top_fiora)) else float("nan"),
                matched_g2_weight,
                matched_fiora_weight,
                g2_scale=matched_g2_scale,
                fiora_scale=matched_fiora_scale,
            )
            for i in range(n_db)
        ]
        v_n = [
            _combine_matched_neural(
                float(vc.get(neural_key, float("nan"))),
                float(vc.get("g2_hybrid", float("nan"))),
                float(vc.get("fiora_hybrid", float("nan"))),
                matched_g2_weight,
                matched_fiora_weight,
                g2_scale=matched_g2_scale,
                fiora_scale=matched_fiora_scale,
            )
            for vc in v_pool
        ]
    else:
        db_n = [float(db_top_neural[i]) if i < len(db_top_neural) else float("nan") for i in range(n_db)]
        v_n = [float(vc.get(neural_key, float("nan"))) for vc in v_pool]
    suf_max, dmax = _compute_suffix_max_guarded(db_n)

    out: list[tuple[str, Any]] = []
    vi = 0
    di = 0
    n_r1 = 0
    n_r2 = 0
    n_r3 = 0
    n_tail = 0

    gap_sc = (
        float(elig[0].get(score_key, -1e9)) - float(elig[1].get(score_key, -1e9))
        if len(elig) >= 2
        else 0.0
    )
    if not math.isfinite(gap_sc):
        gap_sc = 0.0

    if allow_rank1 and v_pool:
        v0 = v_pool[0]
        v0_n = v_n[0]
        v0_ps = max(float(v0.get("ps_modcos", 0.0)), float(v0.get("batch_ps_modcos", 0.0)))
        r1_ref_val = dmax if str(r1_ref) == "dmax" else db_n[0]
        r1_bonus = 0.0
        if float(r1_gap_weight) > 0.0 and gap_sc > 0.0:
            r1_bonus += float(r1_gap_weight) * min(gap_sc, float(r1_gap_cap))
        if float(r1_npar_weight) > 0.0:
            nt01 = max(0.0, float(v0.get("n_par_t0", 0.0)) + float(v0.get("n_par_t1", 0.0)))
            r1_bonus += float(r1_npar_weight) * math.log1p(nt01)
        if (
            (float(lib_max) < float(r1_lib_gate))
            and math.isfinite(v0_n)
            and math.isfinite(r1_ref_val)
            and (((v0_n - r1_ref_val) + r1_bonus) >= float(tau1))
            and (v0_ps >= float(ps1_min))
        ):
            out.append(("vnp", v0))
            vi = 1
            n_r1 = 1
            if len(out) < top_k:
                out.append(("db", 0))
            di = 1
        else:
            out.append(("db", 0))
            di = 1
    else:
        out.append(("db", 0))
        di = 1

    # Strict order-preserving two-pointer merge for DB[1:] vs remaining virtual candidates
    while len(out) < top_k and di < n_db:
        if vi < len(v_pool):
            vc = v_pool[vi]
            vn = v_n[vi]
            sn = suf_max[di]
            if math.isfinite(vn) and math.isfinite(sn):
                req = float(delta_r2) if di == 1 else float(delta_tail)
                if (vn - sn) >= req:
                    out.append(("vnp", vc))
                    if di == 1:
                        n_r2 += 1
                    elif di == 2:
                        n_r3 += 1
                    else:
                        n_tail += 1
                    vi += 1
                    continue
        out.append(("db", di))
        di += 1

    out = out[:top_k]

    # Unconditional hard invariants
    assert len(out) <= top_k
    if not allow_rank1:
        assert out[0] == ("db", 0), "mass_vnp sufmax KEEP1 Rank-1 lock violated!"
    out_keys = [base_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in out]
    assert len(out_keys) == len(set(out_keys)), "Duplicate comp_key emitted by place_mass_vnp_sufmax!"

    return out, {
        "n_inserted": n_r1 + n_r2 + n_r3 + n_tail,
        "n_r1": n_r1,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "n_tail": n_tail,
        "lib_gated": False,
        "r1_gap_p2": round(float(gap_sc), 5),
    }


# ---------------------------------------------------------------------------
# Internal Scoring Helpers (Reuse Loaded Stage Models — Zero Reloads!)
# ---------------------------------------------------------------------------

def _zscore_within_mol(vals: np.ndarray, mol_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    if len(vals) == 0:
        return out
    order = np.argsort(mol_ids, kind="mergesort")
    ms = mol_ids[order]
    cuts = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = order[a:b]
        v = vals[idx]
        fin = np.isfinite(v)
        if int(fin.sum()) >= 2:
            mu = float(np.mean(v[fin]))
            sd = float(np.std(v[fin]))
            if sd > 1e-12:
                out[idx[fin]] = (v[fin] - mu) / sd
    return out


def _centered_within_mol(vals: np.ndarray, mol_ids: np.ndarray, scale: float) -> np.ndarray:
    """Scale-preserving within-molecule centering `(v - mean_m(v)) / scale`.

    Non-finite entries and molecules with `< 2` finite candidates map cleanly to `0.0`
    (never amplifies flat-channel noise or emits NaN/Inf).
    """
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    arr = np.asarray(vals, dtype=np.float64)
    mi = np.asarray(mol_ids, dtype=np.int64)
    inv_scale = 1.0 / max(float(scale), 1e-12)
    order = np.argsort(mi, kind="mergesort")
    ms = mi[order]
    cuts = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = order[a:b]
        v = arr[idx]
        fin = np.isfinite(v)
        if int(fin.sum()) >= 2:
            vf = v[fin]
            out[idx[fin]] = (vf - float(np.mean(vf))) * inv_scale
    return out


def score_stage2_c1_centered(
    *,
    s_neural: np.ndarray,
    rk_mean: np.ndarray,
    g2_ent: np.ndarray,
    g2_cos: np.ndarray,
    fiora_ent: np.ndarray,
    fiora_cos: np.ndarray,
    fl1: np.ndarray,
    fl2: np.ndarray,
    w13_h2: np.ndarray,
    w13_h1: np.ndarray,
    ana: np.ndarray,
    mass_err_ppm: np.ndarray,
    ps_modcos: np.ndarray,
    batch_ps_modcos: np.ndarray,
    best_logodds: np.ndarray,
    n_par_t0: np.ndarray,
    n_par_t1: np.ndarray,
    n_par_e1: np.ndarray,
    lo_2step: np.ndarray,
    n_par_e3: np.ndarray,
    mol_ids: np.ndarray,
    weights: Sequence[float] = V2_U2_C1_STAGE2_WEIGHTS,
    scales: Sequence[float] = V2_U2_C1_STAGE2_SCALES,
) -> np.ndarray:
    """Wave 27A Stage-2 `C1_centered_3a_only` linear scorer (21 strictly non-negative weights).

    Un-collapses per-channel spectral evidence via scale-preserving within-molecule centering
    plus clean route/parent features. Strictly NaN-safe and invariant to candidate row order.
    """
    w = np.asarray(weights, dtype=np.float64)
    sc = np.asarray(scales, dtype=np.float64)
    assert len(w) == 21 and len(sc) == 12
    mi = np.asarray(mol_ids, dtype=np.int64)
    ppm_arr = np.asarray(mass_err_ppm, dtype=np.float64)
    neg_abs_ppm = np.where(np.isfinite(ppm_arr), -np.abs(ppm_arr), np.nan)

    c_cv2 = _centered_within_mol(np.asarray(s_neural, dtype=np.float64), mi, float(sc[0]))
    c_rk = _centered_within_mol(np.asarray(rk_mean, dtype=np.float64), mi, float(sc[1]))
    c_g2e = _centered_within_mol(np.asarray(g2_ent, dtype=np.float64), mi, float(sc[2]))
    c_g2c = _centered_within_mol(np.asarray(g2_cos, dtype=np.float64), mi, float(sc[3]))
    c_fie = _centered_within_mol(np.asarray(fiora_ent, dtype=np.float64), mi, float(sc[4]))
    c_fic = _centered_within_mol(np.asarray(fiora_cos, dtype=np.float64), mi, float(sc[5]))
    c_fl1 = _centered_within_mol(np.asarray(fl1, dtype=np.float64), mi, float(sc[6]))
    c_fl2 = _centered_within_mol(np.asarray(fl2, dtype=np.float64), mi, float(sc[7]))
    c_h2 = _centered_within_mol(np.asarray(w13_h2, dtype=np.float64), mi, float(sc[8]))
    c_h1 = _centered_within_mol(np.asarray(w13_h1, dtype=np.float64), mi, float(sc[9]))
    c_ana = _centered_within_mol(np.asarray(ana, dtype=np.float64), mi, float(sc[10]))
    c_ppm = _centered_within_mol(neg_abs_ppm, mi, float(sc[11]))

    ps_v = np.nan_to_num(np.asarray(ps_modcos, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    bmc_v = np.nan_to_num(np.asarray(batch_ps_modcos, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lo1_raw = np.nan_to_num(np.asarray(best_logodds, dtype=np.float64), nan=-10.0, posinf=0.0, neginf=-10.0)
    lo1_v = np.where(lo1_raw > -9.0, lo1_raw, 0.0)
    nt0_v = np.maximum(np.nan_to_num(np.asarray(n_par_t0, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    nt1_v = np.maximum(np.nan_to_num(np.asarray(n_par_t1, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    ne1_v = np.maximum(np.nan_to_num(np.asarray(n_par_e1, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    lo3_raw = np.nan_to_num(np.asarray(lo_2step, dtype=np.float64), nan=-10.0, posinf=0.0, neginf=-10.0)
    lo3_v = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
    ne3_v = np.maximum(np.nan_to_num(np.asarray(n_par_e3, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    any_1step_v = ((nt0_v + nt1_v + ne1_v) > 0.0).astype(np.float64)

    return (
        w[0] * c_cv2
        + w[1] * c_rk
        + w[2] * c_g2e
        + w[3] * c_g2c
        + w[4] * c_fie
        + w[5] * c_fic
        + w[6] * c_fl1
        + w[7] * c_fl2
        + w[8] * c_h2
        + w[9] * c_h1
        + w[10] * c_ana
        + w[11] * c_ppm
        + w[12] * ps_v
        + w[13] * bmc_v
        + w[14] * lo1_v
        + w[15] * np.log1p(nt0_v)
        + w[16] * np.log1p(nt1_v)
        + w[17] * np.log1p(ne1_v)
        + w[18] * lo3_v
        + w[19] * np.log1p(ne3_v)
        + w[20] * any_1step_v
    )


def densify_ens4_raw(
    e_off: np.ndarray,
    e_idx: np.ndarray,
    e_cnt: np.ndarray,
    start: int,
    stop: int,
) -> np.ndarray:
    """Build `(stop - start, 4096)` float32 matrix of raw Morgan counts matching `step3_enumerate_and_score.py` & `main`."""
    bs_len = int(stop) - int(start)
    dense = np.zeros((bs_len, 4096), dtype=np.float32)
    if bs_len <= 0:
        return dense
    a, b = int(e_off[start]), int(e_off[stop])
    if b > a:
        seg_lens = np.diff(e_off[start : stop + 1])
        r_local = np.repeat(np.arange(bs_len, dtype=np.int64), seg_lens)
        dense[r_local, e_idx[a:b].astype(np.int64)] = e_cnt[a:b].astype(np.float32)
    return dense


def _pool_ens4_single_ckpt(
    cand_emb_c: np.ndarray,  # (M_uniq, D)
    q_vecs_c: np.ndarray,    # (N_spec, D)
    spec_rk: Mapping[str, Any],
    row_mol: np.ndarray,
    row_uid: np.ndarray,
    aw_table: Mapping[str, float] | None,
    lse_tau: float | None,
    default_aw: float | None,
) -> np.ndarray:
    """Compute exact pooled `ens4` cosines `(N_rows,)` for one checkpoint (25x lower peak RAM)."""
    n_rows = len(row_mol)
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0:
        return out

    smol = np.asarray(spec_rk["mol"], dtype=np.int64)
    soff = np.asarray(spec_rk["off"], dtype=np.int64)
    has_peaks = np.diff(soff) > 0
    sadd = spec_rk["adduct"]
    eff_def = float(default_aw) if default_aw is not None else 1.0
    sw = np.array(
        [float(aw_table.get(str(a), eff_def)) if aw_table is not None else 1.0 for a in sadd],
        dtype=np.float64,
    )

    spec_by_mol: dict[int, np.ndarray] = {}
    for mi in np.unique(row_mol).tolist():
        spec_by_mol[int(mi)] = np.flatnonzero(smol == int(mi))

    ord_r = np.argsort(row_mol, kind="mergesort")
    rm_s = row_mol[ord_r]
    cuts = np.flatnonzero(np.r_[True, rm_s[1:] != rm_s[:-1], True])

    for a, b in zip(cuts[:-1], cuts[1:]):
        rr = ord_r[a:b]
        mi = int(rm_s[a])
        sidx = spec_by_mol.get(mi)
        if sidx is None or len(sidx) == 0:
            continue
        uids = row_uid[rr]
        hp_m = has_peaks[sidx]
        w_m = sw[sidx]

        qv = np.asarray(q_vecs_c[sidx], dtype=np.float64)
        fin_q = np.isfinite(qv).all(axis=1)
        use = contrastive.used_spectra(hp_m, fin_q)
        if not use.any():
            continue
        qv_u = qv[use]
        w_u = w_m[use]
        ce = cand_emb_c[uids].astype(np.float64, copy=False)  # (K, D)
        sims = ce @ qv_u.T  # (K, S_u)
        if lse_tau is not None and lse_tau > 0.0:
            log_w = np.log(np.maximum(w_u, 1e-12))
            scaled = sims / float(lse_tau) + log_w[None, :]
            mx = np.max(scaled, axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.sum(np.exp(scaled - mx), axis=1))
            out[rr] = float(lse_tau) * (lse - math.log(float(np.sum(w_u))))
        else:
            out[rr] = (sims @ w_u) / max(float(np.sum(w_u)), 1e-12)
    return out


def _pool_ens4_query_cosines(
    cand_embs: np.ndarray,  # (N_ck, M_uniq, D)
    q_vecs_per_ckpt: Sequence[np.ndarray],  # list of (N_spec, D)
    spec_rk: Mapping[str, Any],
    row_mol: np.ndarray,
    row_uid: np.ndarray,
    aw_table: Mapping[str, float] | None,
    lse_tau: float | None,
    default_aw: float | None,
) -> np.ndarray:
    """Compute exact per-checkpoint pooled `ens4` cosines `(N_ck, N_rows)` using cached query vectors."""
    n_ck = len(q_vecs_per_ckpt)
    n_rows = len(row_mol)
    out = np.full((n_ck, n_rows), np.nan, dtype=np.float64)
    for ci in range(n_ck):
        out[ci] = _pool_ens4_single_ckpt(
            cand_embs[ci], q_vecs_per_ckpt[ci], spec_rk, row_mol, row_uid, aw_table, lse_tau, default_aw,
        )
    return out


def _compkeys_rdkit_chunk(smiles_chunk: list[str]) -> list[str | None]:
    from rdkit import RDLogger
    from pipeline.formula_to_isomer.structures import competition_key as _competition_key

    RDLogger.DisableLog("rdApp.*")
    out: list[str | None] = []
    for s in smiles_chunk:
        if not isinstance(s, str) or not s:
            out.append(None)
            continue
        try:
            out.append(_competition_key(s))
        except Exception:
            out.append(None)
    return out


def _batch_competition_keys_safe(smiles: Sequence[str], n_threads: int) -> list[str | None]:
    if not smiles:
        return []
    if fast_chem.is_available():
        return fast_chem.batch_competition_keys(smiles, n_threads=n_threads)
    smi_list = list(smiles)
    n = len(smi_list)
    n_w = min(4, max(1, int(n_threads)))
    if n >= 512 and n_w > 1 and _can_spawn():
        step = max(128, min(2048, (n + n_w * 2 - 1) // (n_w * 2)))
        chunks = [smi_list[i : i + step] for i in range(0, n, step)]
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(min(n_w, len(chunks)), initializer=_init_rdkit_worker) as pool:
                parts = pool.map(_compkeys_rdkit_chunk, chunks, chunksize=1)
            out: list[str | None] = []
            for p in parts:
                out.extend(p)
            return out
        except Exception:
            pass
    return _compkeys_rdkit_chunk(smi_list)


def _get_rdkit_stage1_gens() -> tuple[Any, Any, Any]:
    global _RDKIT_GENS
    if _RDKIT_GENS is None:
        from rdkit import RDLogger
        from rdkit.Chem import rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        g_e4 = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=4096, countSimulation=True, includeChirality=False,
        )
        g_r2 = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=4096, countSimulation=False, includeChirality=False,
        )
        g_r3 = rdFingerprintGenerator.GetMorganGenerator(
            radius=3, fpSize=1024, countSimulation=False, includeChirality=False,
        )
        _RDKIT_GENS = (g_e4, g_r2, g_r3)
    return _RDKIT_GENS


def _featurize_stage1_rdkit_chunk(
    smiles_chunk: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-parse pure-RDKit Stage-1 featurizer matching `fast_chem.batch_tier1_featurize` bit-for-bit.

    Computes `ens4` Morgan-4096 count FP (uint16 sorted indices/counts) on the raw mol BEFORE
    `RemoveStereochemistry`, then strips stereochemistry in-place to compute packed `fp5286`
    (`[Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3]`).
    """
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    from pipeline.subformula_ranker.fp_targets import pack_bits_5286

    g_e4, g_r2, g_r3 = _get_rdkit_stage1_gens()
    n = len(smiles_chunk)
    e_lens = np.full(n, -1, dtype=np.int32)
    idx_list: list[np.ndarray] = []
    cnt_list: list[np.ndarray] = []
    fp_packed = np.zeros((n, 661), dtype=np.uint8)
    fp_ok = np.zeros(n, dtype=bool)
    for i, smi in enumerate(smiles_chunk):
        if not isinstance(smi, str) or not smi:
            continue
        try:
            m = Chem.MolFromSmiles(smi)
        except Exception:
            m = None
        if m is None:
            continue
        # (1) ens4 count FP on raw mol BEFORE RemoveStereochemistry (exact match to fast_chem_native.cpp:2298)
        try:
            nz = g_e4.GetCountFingerprint(m).GetNonzeroElements()
            keys = sorted(nz)
            e_lens[i] = len(keys)
            if keys:
                idx_list.append(np.fromiter(keys, dtype=np.uint16, count=len(keys)))
                cnt_list.append(np.fromiter((min(int(nz[k]), 65535) for k in keys), dtype=np.uint16, count=len(keys)))
        except Exception:
            e_lens[i] = -1
        # (2) Strip stereochemistry in-place for fp5286
        try:
            Chem.RemoveStereochemistry(m)
            b1 = g_r2.GetFingerprintAsNumPy(m).astype(np.uint8, copy=False)
            b2 = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)[1:167]
            b3 = g_r3.GetFingerprintAsNumPy(m).astype(np.uint8, copy=False)
            fp_packed[i] = pack_bits_5286(np.concatenate([b1, b2, b3], axis=0))
            fp_ok[i] = True
        except Exception:
            fp_packed[i] = 0
            fp_ok[i] = False
    e_idx = np.concatenate(idx_list) if idx_list else np.zeros(0, dtype=np.uint16)
    e_cnt = np.concatenate(cnt_list) if cnt_list else np.zeros(0, dtype=np.uint16)
    return e_lens, e_idx, e_cnt, fp_packed, fp_ok


def _featurize_stage1_safe(
    smiles: Sequence[str],
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(e_lens, e_idx, e_cnt, fp5286_packed, fp5286_ok)` using C++ fast_chem or spawned pure-RDKit fallback."""
    if not smiles:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.uint16),
            np.zeros(0, dtype=np.uint16),
            np.zeros((0, 661), dtype=np.uint8),
            np.zeros(0, dtype=bool),
        )
    if fast_chem.has_tier1_native():
        feat = fast_chem.batch_tier1_featurize(smiles, include_compkey=False, n_threads=n_threads)
        e_lens, e_idx, e_cnt = feat["ens4"]
        fp_packed, fp_ok = feat["fp5286"]
        return e_lens, e_idx, e_cnt, fp_packed, fp_ok
    smi_list = list(smiles)
    n = len(smi_list)
    n_w = min(4, max(1, int(n_threads)))
    if n >= 512 and n_w > 1 and _can_spawn():
        step = max(128, min(2048, (n + n_w * 2 - 1) // (n_w * 2)))
        chunks = [smi_list[i : i + step] for i in range(0, n, step)]
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(min(n_w, len(chunks)), initializer=_init_rdkit_worker) as pool:
                parts = pool.map(_featurize_stage1_rdkit_chunk, chunks, chunksize=1)
            e_lens = np.concatenate([p[0] for p in parts])
            idx_nonempty = [p[1] for p in parts if len(p[1]) > 0]
            cnt_nonempty = [p[2] for p in parts if len(p[2]) > 0]
            e_idx = np.concatenate(idx_nonempty) if idx_nonempty else np.zeros(0, dtype=np.uint16)
            e_cnt = np.concatenate(cnt_nonempty) if cnt_nonempty else np.zeros(0, dtype=np.uint16)
            fp_packed = np.vstack([p[3] for p in parts])
            fp_ok = np.concatenate([p[4] for p in parts])
            return e_lens, e_idx, e_cnt, fp_packed, fp_ok
        except Exception:
            pass
    return _featurize_stage1_rdkit_chunk(smi_list)


def _featurize_ens4_only_rdkit_chunk(
    smiles_chunk: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-RDKit `ens4` Morgan-4096 count FP matching `fast_chem.batch_ens4_fingerprints` bit-for-bit."""
    from rdkit import Chem

    g_e4, _, _ = _get_rdkit_stage1_gens()
    n = len(smiles_chunk)
    e_lens = np.full(n, -1, dtype=np.int32)
    idx_list: list[np.ndarray] = []
    cnt_list: list[np.ndarray] = []
    for i, smi in enumerate(smiles_chunk):
        if not isinstance(smi, str) or not smi:
            continue
        try:
            m = Chem.MolFromSmiles(smi)
        except Exception:
            m = None
        if m is None:
            continue
        try:
            nz = g_e4.GetCountFingerprint(m).GetNonzeroElements()
            keys = sorted(nz)
            e_lens[i] = len(keys)
            if keys:
                idx_list.append(np.asarray(keys, dtype=np.uint16))
                cnt_list.append(np.asarray([min(65535, int(nz[k])) for k in keys], dtype=np.uint16))
        except Exception:
            e_lens[i] = -1
    e_idx = np.concatenate(idx_list) if idx_list else np.zeros(0, dtype=np.uint16)
    e_cnt = np.concatenate(cnt_list) if cnt_list else np.zeros(0, dtype=np.uint16)
    return e_lens, e_idx, e_cnt


def _featurize_ens4_only_safe(
    smiles: Sequence[str],
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast `ens4`-only featurizer (native `fast_chem` or spawned pure-RDKit fallback) for E3 COCONUT pre-screen."""
    if not smiles:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint16)
    if fast_chem.is_available():
        return fast_chem.batch_ens4_fingerprints(smiles, n_threads=n_threads)
    smi_list = list(smiles)
    n = len(smi_list)
    n_w = min(4, max(1, int(n_threads)))
    if n >= 512 and n_w > 1 and _can_spawn():
        step = max(128, min(2048, (n + n_w * 2 - 1) // (n_w * 2)))
        chunks = [smi_list[i : i + step] for i in range(0, n, step)]
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(min(n_w, len(chunks)), initializer=_init_rdkit_worker) as pool:
                parts = pool.map(_featurize_ens4_only_rdkit_chunk, chunks, chunksize=1)
            e_lens = np.concatenate([p[0] for p in parts])
            idx_nonempty = [p[1] for p in parts if len(p[1]) > 0]
            cnt_nonempty = [p[2] for p in parts if len(p[2]) > 0]
            e_idx = np.concatenate(idx_nonempty) if idx_nonempty else np.zeros(0, dtype=np.uint16)
            e_cnt = np.concatenate(cnt_nonempty) if cnt_nonempty else np.zeros(0, dtype=np.uint16)
            return e_lens, e_idx, e_cnt
        except Exception:
            pass
    return _featurize_ens4_only_rdkit_chunk(smi_list)


def _score_fp5286_safe(fp_packed: np.ndarray, q_logits: np.ndarray, n_threads: int = 1) -> np.ndarray:
    if len(fp_packed) == 0:
        return np.zeros(0, dtype=np.float64)
    return fast_chem.score_fp5286_packed(fp_packed, q_logits, n_threads=n_threads).astype(np.float64)


def _glacier_score_virtuals(
    *,
    virt_rows: Sequence[Mapping[str, Any]],
    spec_rk: Mapping[str, Any],
    opts: Mapping[str, Any],
    eff_neg_null_energy: str,
    model_cache: dict[str, Any] | None,
    threads: int | None,
    processes: int | None,
    log: Callable[[str], None] = print,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score Stage-2 virtual candidates with exact routed `GLACIER v2` (pos+neg, hybrid, 0.5 entropy).

    When `return_components=True` (Wave 27A `c1_scorer` modes), returns `(g2_hybrid, g2_cos, g2_ent)`
    from the already-computed per-scan cosine and entropy similarities at zero extra simulation cost.
    """
    n_v = len(virt_rows)
    out = np.full(n_v, np.nan, dtype=np.float64)
    out_cos = np.full(n_v, np.nan, dtype=np.float64) if return_components else None
    out_ent = np.full(n_v, np.nan, dtype=np.float64) if return_components else None
    pos_ckpt = opts.get("glacier_pos_checkpoint")
    neg_ckpt = opts.get("glacier_neg_checkpoint")
    if n_v == 0 or (pos_ckpt is None and neg_ckpt is None):
        return (out, out_cos, out_ent) if return_components else out

    metric = str(opts.get("glacier_metric") or "hybrid")
    ent_w = float(opts.get("glacier_entropy_weight") or 0.5)
    pos_inst = str(opts.get("glacier_pos_instrument") or "timsTOF")
    neg_inst = str(opts.get("glacier_neg_instrument") or "timsTOF")
    null_en = str(opts.get("glacier_null_energy") or "merge204060")
    merge_mode = str(opts.get("glacier_merge_mode") or "bpi")
    g_bs = int(opts.get("glacier_batch_size") or 64)
    n_threads = int(threads or min(8, os.cpu_count() or 1))
    n_procs = max(1, int(processes or min(4, os.cpu_count() or 1)))

    smol = np.asarray(spec_rk["mol"], dtype=np.int64)
    sadd = spec_rk["adduct"]
    sprec = np.asarray(spec_rk["precursor_mz"], dtype=np.float64)
    soff = np.asarray(spec_rk["off"], dtype=np.int64)
    smz = np.asarray(spec_rk["mz"], dtype=np.float64)
    sit = np.asarray(spec_rk["it"], dtype=np.float64)
    sener = spec_rk.get("energies")

    by_mol_rows: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(virt_rows):
        by_mol_rows[int(r["mol_idx"])].append(i)

    # Prepare per-scan comparable spectra + energy plan per active molecule
    scan_by_mol: dict[int, list[tuple[float, np.ndarray, np.ndarray, str, tuple, str, str]]] = {}
    pos_need: dict[tuple[str, float, str], set[str]] = defaultdict(set)
    neg_need: dict[tuple[str, float, str], set[str]] = defaultdict(set)

    for mi, ridxs in by_mol_rows.items():
        smis_m = [str(virt_rows[i]["smiles"]) for i in ridxs]
        sidx = np.flatnonzero(smol == mi)
        items = []
        for si in sidx.tolist():
            ad = str(sadd[si]) if sadd[si] is not None else ""
            pmz = float(sprec[si])
            p0, p1 = int(soff[si]), int(soff[si + 1])
            c = simulated.comparable(smz[p0:p1], sit[p0:p1], pmz, ad)
            if c is None:
                continue
            fam = simulated.FAMILY.get(ad)
            if fam is None:
                continue
            ce_v = sener[si] if (sener is not None and si < len(sener)) else None
            if fam == "H" and pos_ckpt is not None:
                plan = simulated.resolve_energy_plan(ce_v, null_policy=null_en, merge_mode=merge_mode)
                items.append((c[0], c[1], c[2], "H", plan, "[M+H]+", pos_inst))
                for ev, _ in plan:
                    pos_need[("[M+H]+", float(ev), pos_inst)].update(smis_m)
            elif fam != "H" and neg_ckpt is not None:
                plan = simulated.resolve_energy_plan(ce_v, null_policy=eff_neg_null_energy, merge_mode=merge_mode)
                items.append((c[0], c[1], c[2], "N", plan, ad, neg_inst))
                for ev, _ in plan:
                    neg_need[(ad, float(ev), neg_inst)].update(smis_m)
        scan_by_mol[mi] = items

    pos_jobs = {k: sorted(v) for k, v in pos_need.items() if v}
    neg_jobs = {k: sorted(v) for k, v in neg_need.items() if v}

    pos_sims: dict = {}
    neg_sims: dict = {}
    if pos_jobs and pos_ckpt is not None:
        pos_sims = simulated.simulate_missing_multi(
            pos_jobs, pos_ckpt, None, processes=n_procs, threads=n_threads,
            batch_size=g_bs, model_cache=model_cache, log=lambda *_: None,
        )[0]
    if neg_jobs and neg_ckpt is not None:
        neg_sims = simulated.simulate_missing_multi(
            neg_jobs, neg_ckpt, None, processes=n_procs, threads=n_threads,
            batch_size=g_bs, model_cache=model_cache, log=lambda *_: None,
        )[0]

    for mi, ridxs in by_mol_rows.items():
        scans_m = scan_by_mol.get(mi)
        if not scans_m:
            continue
        for ridx in ridxs:
            smi = str(virt_rows[ridx]["smiles"])
            vals: list[float] = []
            cos_vals: list[float] = []
            ent_vals: list[float] = []
            for cut, mmz, mw, fam, plan, ad_k, inst_k in scans_m:
                src = pos_sims if fam == "H" else neg_sims
                if len(plan) == 1:
                    ev0 = float(plan[0][0])
                    got = src.get((ad_k, ev0, inst_k), {}).get(smi)
                    if got is None:
                        continue
                    smz_s, sit_s = got
                else:
                    pairs = []
                    for ev, wt in plan:
                        got = src.get((ad_k, float(ev), inst_k), {}).get(smi)
                        if got is not None:
                            pairs.append((got[0], got[1], float(wt)))
                    if not pairs:
                        continue
                    smz_s, sit_s = simulated.merge_energy_spectra(pairs)
                if smz_s is None or len(smz_s) == 0:
                    continue
                if metric == "hybrid":
                    c_sc = float(simulated.cosine(cut, mmz, mw, smz_s, sit_s))
                    e_sc = float(simulated.entropy_similarity(cut, mmz, mw, smz_s, sit_s))
                    sc = (1.0 - ent_w) * c_sc + ent_w * e_sc
                elif metric == "entropy":
                    e_sc = float(simulated.entropy_similarity(cut, mmz, mw, smz_s, sit_s))
                    c_sc = float(simulated.cosine(cut, mmz, mw, smz_s, sit_s)) if return_components else float("nan")
                    sc = e_sc
                else:
                    c_sc = float(simulated.cosine(cut, mmz, mw, smz_s, sit_s))
                    e_sc = float(simulated.entropy_similarity(cut, mmz, mw, smz_s, sit_s)) if return_components else float("nan")
                    sc = c_sc
                if math.isfinite(sc):
                    vals.append(sc)
                if return_components:
                    if math.isfinite(c_sc):
                        cos_vals.append(c_sc)
                    if math.isfinite(e_sc):
                        ent_vals.append(e_sc)
            if vals:
                out[ridx] = float(np.mean(vals))
            if return_components:
                if cos_vals:
                    out_cos[ridx] = float(np.mean(cos_vals))
                if ent_vals:
                    out_ent[ridx] = float(np.mean(ent_vals))
    return (out, out_cos, out_ent) if return_components else out


# ---------------------------------------------------------------------------
# Main Production Entrypoint (Called from `fusion.finalize_and_write_mode`)
# ---------------------------------------------------------------------------

def apply_mass_vnp_post_stage(
    *,
    ranked: pa.Table,
    mt: pa.Table,
    molecules: Sequence[str],
    mol: np.ndarray,
    keys,
    col: Mapping[str, np.ndarray],
    short: np.ndarray | None,
    library: np.ndarray,
    spec: Mapping[str, Any],
    spectra_path: Path,
    cfg: combiner.Configuration,
    opts: Mapping[str, Any],
    mode_reference,
    mode_hide,
    ranker,
    combiner_v2_cfg: Mapping[str, Any] | None,
    cv2_new_sp_short: np.ndarray | None,
    per_ckpt_cos: Mapping[str, Any] | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fiora_v2_short: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    eff_neg_null_energy: str,
    keep: int,
    threads: int | None,
    processes: int | None,
    bdn_cache: dict[str, Any] | None = None,
    model_cache: dict[str, Any] | None = None,
    stage1_chunk_size: int = STAGE1_CHUNK_SIZE,
    _selftest_dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Run Wave 19A Exact-Mass Inverse-Delta 1-Step VNP post-stage (strictly after BDN + KEEP1 IDF + deep_reach).

    Returns `(new_ranked, new_mt, telemetry_dict)`. When `mass_vnp_dir` is None, never call this function.
    """
    t0 = time.time()
    mass_vnp_dir = opts.get("mass_vnp_dir")
    if mass_vnp_dir is None:
        raise ValueError("apply_mass_vnp_post_stage called without mass_vnp_dir")

    mode_name, mcfg = resolve_mode_params(opts.get("mass_vnp_mode"))
    k_stage2 = int(mcfg["k_stage2"])
    k2 = int(mcfg["k2"])
    tau2 = float(mcfg["tau2"])
    k3 = int(mcfg["k3"])
    tau3 = float(mcfg["tau3"])
    lib_gate = float(mcfg["lib_gate"])
    is_v2 = bool(mcfg.get("v2", False))
    use_u2 = bool(mcfg.get("u2", False))
    use_u3_b2 = bool(mcfg.get("u3_b2", False))
    use_c1 = bool(mcfg.get("c1_scorer", False))
    use_sufmax = bool(mcfg.get("sufmax", False))
    allow_rank1 = bool(mcfg.get("allow_rank1", False))
    tau1 = float(mcfg.get("tau1", 9.0))
    ps1_min = float(mcfg.get("ps1_min", 0.0))
    r1_lib_gate = float(mcfg.get("r1_lib_gate", 0.60))
    r1_ref = str(mcfg.get("r1_ref", "d0"))
    delta_r2 = float(mcfg.get("delta_r2", 2.0))
    delta_tail = float(mcfg.get("delta_tail", 0.5))
    k_max = int(mcfg.get("k_max", 25))
    matched_g2_w = float(mcfg.get("matched_g2_weight", 0.0))
    matched_fi_w = float(mcfg.get("matched_fiora_weight", 0.0))
    r1_gap_w = float(mcfg.get("r1_gap_weight", 0.0))
    r1_npar_w = float(mcfg.get("r1_npar_weight", 0.0))
    n_mol = len(molecules)
    mol_to_idx = {str(m): i for i, m in enumerate(molecules)}
    n_threads = int(threads or min(8, os.cpu_count() or 1))
    n_procs = max(1, int(processes or min(4, os.cpu_count() or 1)))
    mcache = model_cache if model_cache is not None else {}

    assets = load_mass_vnp_assets(mass_vnp_dir, cache=bdn_cache, log=log)
    if use_u2 and not bool(assets.get("has_u2_reactions", False)):
        raise ValueError(
            f"mass_vnp_mode={mode_name!r} requires u2_reactions in {assets['dir']}/rxn_logodds.json"
        )
    if use_u3_b2 and (len(assets["u2_rxns"]) != 277 or int(assets.get("n_tier2_parents", -1)) != 0):
        raise ValueError(
            f"mass_vnp_mode={mode_name!r} requires Wave 30A U3_B2_bio assets "
            f"(277 reactions, 0 Tier-2 parents) in {assets['dir']}; got "
            f"n_rxns={len(assets['u2_rxns'])}, n_tier2_parents={assets.get('n_tier2_parents')}"
        )
    n_rxns_active = len(assets["u2_rxns"]) if use_u2 else len(RXNS)
    n_u2_rxns_active = int(assets.get("n_u2_rxns", 0)) if use_u2 else 0
    n_tier2_parents = int(assets.get("n_tier2_parents", 0))

    # 1. Per-molecule lib_max and DB ranked/shortlist structures
    lib_max_by_mol = np.zeros(n_mol, dtype=np.float64)
    if len(library) > 0:
        fin_lib = np.isfinite(library)
        if fin_lib.any():
            np.maximum.at(lib_max_by_mol, mol[fin_lib], library[fin_lib])

    keys_list = keys.to_pylist() if hasattr(keys, "to_pylist") else [str(k) for k in keys]
    short_arr = np.asarray(short, dtype=np.int64) if short is not None else np.arange(len(mol), dtype=np.int64)
    sl_keys_by_mol: dict[int, set[str]] = defaultdict(set)
    for s_idx in short_arr.tolist():
        sl_keys_by_mol[int(mol[s_idx])].add(str(keys_list[s_idx]))

    # Extract current ranked rows per molecule (post-BDN, post-KEEP1 IDF, post-deep_reach)
    ranked_df = ranked.to_pandas()
    ranked_rows_by_mol: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in ranked_df.to_dict(orient="records"):
        mi = mol_to_idx.get(str(row["molecule_id"]))
        if mi is not None:
            ranked_rows_by_mol[mi].append(row)

    eligible_mols: list[int] = []
    n_lib_gated = 0
    for mi in range(n_mol):
        if float(lib_max_by_mol[mi]) >= lib_gate:
            n_lib_gated += 1
            continue
        if len(ranked_rows_by_mol.get(mi, ())) < 2:
            # Need at least Rank 1 + Rank 2 to safely apply KEEP1 Rank-2+ placement
            continue
        eligible_mols.append(mi)

    reused_models = {
        "ens4": False,
        "w13c1": False,
        "glacier_pos": False,
        "glacier_neg": False,
        "fiora_v2": False,
        "flare_v1": False,
        "flare_v2": False,
        "anacross": False,
    }

    enum_error_mols: list[int] = []
    n_mol_errors = 0
    has_tier1_native = bool(fast_chem.has_tier1_native())
    fast_chem_avail = bool(fast_chem.is_available())
    stage1_chunk_size = max(1, int(stage1_chunk_size))
    n_stage1_chunks = (len(eligible_mols) + stage1_chunk_size - 1) // stage1_chunk_size if eligible_mols else 0

    def _finish_noop(
        stage1_s: float = 0.0,
        stage2_s: float = 0.0,
        n_s1: int = 0,
        n_s2: int = 0,
        n_e1: int = 0,
        n_e3: int = 0,
        commit_selftest: dict[str, Any] | None = None,
    ) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
        el = round(time.time() - t0, 2)
        tot_errs = int(n_mol_errors + len(enum_error_mols))
        tel = {
            "active": True,
            "mode": mode_name,
            "v2_enabled": is_v2,
            "u2_enabled": use_u2,
            "u3_b2_enabled": use_u3_b2,
            "c1_scorer_enabled": use_c1,
            "sufmax_enabled": use_sufmax,
            "matched_g2_weight": matched_g2_w if use_sufmax else None,
            "matched_fiora_weight": matched_fi_w if use_sufmax else None,
            "r1_gap_weight": r1_gap_w if use_sufmax else None,
            "r1_npar_weight": r1_npar_w if use_sufmax else None,
            "n_rxns": n_rxns_active,
            "n_u2_rxns": n_u2_rxns_active,
            "n_tier2_parents": n_tier2_parents,
            "allow_rank1": allow_rank1,
            "r1_ref": r1_ref,
            "delta_r2": delta_r2 if use_sufmax else None,
            "delta_tail": delta_tail if use_sufmax else None,
            "k_max": k_max if use_sufmax else None,
            "k_stage2": k_stage2,
            "k2": k2,
            "tau2": tau2,
            "k3": k3,
            "tau3": tau3,
            "lib_gate": lib_gate,
            "mass_vnp_dir": assets["dir"],
            "assets_sha256": assets["sha256"],
            "has_parent_tier": bool(assets.get("has_parent_tier", False)),
            "has_cascades_2step": bool(assets.get("has_cascades_2step", False)),
            "fast_chem_tier1_native": has_tier1_native,
            "fast_chem_available": fast_chem_avail,
            "stage1_chunk_size": stage1_chunk_size,
            "stage1_chunks": n_stage1_chunks,
            "molecules_total": n_mol,
            "molecules_eligible": len(eligible_mols),
            "molecules_lib_gated": n_lib_gated,
            "molecules_inserted": 0,
            "total_inserted": 0,
            "inserted_r1": 0,
            "inserted_r2": 0,
            "inserted_r3": 0,
            "inserted_tail": 0,
            "n_r1_swaps": 0,
            "rank1_changed_frac": 0.0,
            "n_mol_errors": tot_errs,
            "rank1_locked_verified": True,
            "stage1_candidates_total": n_s1,
            "e1_candidates_total": n_e1,
            "e3_candidates_total": n_e3,
            "stage2_candidates_scored": n_s2,
            "reused_models": reused_models,
            "stage1_s": round(stage1_s, 2),
            "stage2_s": round(stage2_s, 2),
            "elapsed_s": el,
            "seconds": el,
        }
        if commit_selftest is not None:
            tel["commit_selftest"] = commit_selftest
        log(
            f"  mass_vnp ({mode_name}): eligible={len(eligible_mols)}/{n_mol} (lib_gated={n_lib_gated}), "
            f"fast_chem_tier1_native={has_tier1_native}, s1={n_s1:,}, s2={n_s2:,}, inserted=0, "
            f"errors={tot_errs}, rank1_locked=True ({el:.2f} s)"
        )
        return ranked, mt, tel

    if not eligible_mols:
        kaggle_run_type = os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        if (not _selftest_dry_run) and bool(kaggle_run_type) and n_mol <= 12:
            selftest_mols = [mi for mi in range(n_mol) if len(ranked_rows_by_mol.get(mi, ())) >= 2][:2]
            if selftest_mols:
                log(
                    f"  mass_vnp ({mode_name}): Kaggle commit-smoke read-only self-test active "
                    f"(KAGGLE_KERNEL_RUN_TYPE={kaggle_run_type!r}, n_mol={n_mol}, testing {len(selftest_mols)} mols)"
                )
                st_lib = np.ones(len(mol), dtype=np.float64)
                st_lib[np.isin(mol, np.asarray(selftest_mols, dtype=np.int64))] = np.nan
                _, _, st_tel = apply_mass_vnp_post_stage(
                    ranked=ranked,
                    mt=mt,
                    molecules=molecules,
                    mol=mol,
                    keys=keys,
                    col=col,
                    short=short,
                    library=st_lib,
                    spec=spec,
                    spectra_path=spectra_path,
                    cfg=cfg,
                    opts=opts,
                    mode_reference=mode_reference,
                    mode_hide=mode_hide,
                    ranker=ranker,
                    combiner_v2_cfg=combiner_v2_cfg,
                    cv2_new_sp_short=cv2_new_sp_short,
                    per_ckpt_cos=per_ckpt_cos,
                    raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
                    raw_glacier_before_iceberg=raw_glacier_before_iceberg,
                    raw_fiora_v2_short=raw_fiora_v2_short,
                    raw_fl_v1_short=raw_fl_v1_short,
                    raw_fl_v2_short=raw_fl_v2_short,
                    raw_ice_short=raw_ice_short,
                    eff_neg_null_energy=eff_neg_null_energy,
                    keep=keep,
                    threads=threads,
                    processes=processes,
                    bdn_cache=bdn_cache,
                    model_cache=model_cache,
                    stage1_chunk_size=stage1_chunk_size,
                    _selftest_dry_run=True,
                    log=log,
                )
                if int(st_tel.get("n_mol_errors", 0)) != 0 or ((not allow_rank1) and not bool(st_tel.get("rank1_locked_verified", False))):
                    raise RuntimeError(
                        f"mass_vnp Kaggle commit-smoke self-test failed: "
                        f"n_mol_errors={st_tel.get('n_mol_errors')}, "
                        f"rank1_locked_verified={st_tel.get('rank1_locked_verified')}"
                    )
                st_summary = {
                    "triggered": True,
                    "kaggle_run_type": str(kaggle_run_type),
                    "selftest_mol_indices": [int(m) for m in selftest_mols],
                    "u2_enabled": bool(st_tel.get("u2_enabled", use_u2)),
                    "u3_b2_enabled": bool(st_tel.get("u3_b2_enabled", use_u3_b2)),
                    "c1_scorer_enabled": bool(st_tel.get("c1_scorer_enabled", use_c1)),
                    "sufmax_enabled": bool(st_tel.get("sufmax_enabled", use_sufmax)),
                    "matched_g2_weight": st_tel.get("matched_g2_weight"),
                    "matched_fiora_weight": st_tel.get("matched_fiora_weight"),
                    "r1_gap_weight": st_tel.get("r1_gap_weight"),
                    "r1_npar_weight": st_tel.get("r1_npar_weight"),
                    "c1_channel_health": st_tel.get("c1_channel_health"),
                    "n_rxns": int(st_tel.get("n_rxns", n_rxns_active)),
                    "n_u2_rxns": int(st_tel.get("n_u2_rxns", n_u2_rxns_active)),
                    "n_tier2_parents": int(st_tel.get("n_tier2_parents", n_tier2_parents)),
                    "fast_chem_tier1_native": bool(st_tel.get("fast_chem_tier1_native", False)),
                    "fast_chem_available": bool(st_tel.get("fast_chem_available", False)),
                    "stage1_candidates_total": int(st_tel.get("stage1_candidates_total", 0)),
                    "stage2_candidates_scored": int(st_tel.get("stage2_candidates_scored", 0)),
                    "dry_run_inserted": int(st_tel.get("total_inserted", 0)),
                    "n_mol_errors": int(st_tel.get("n_mol_errors", 0)),
                    "rank1_locked_verified": bool(st_tel.get("rank1_locked_verified", False)),
                    "reused_models": dict(st_tel.get("reused_models") or {}),
                    "stage1_s": float(st_tel.get("stage1_s", 0.0)),
                    "stage2_s": float(st_tel.get("stage2_s", 0.0)),
                    "elapsed_s": float(st_tel.get("elapsed_s", 0.0)),
                    "output_discarded_unchanged": True,
                }
                log(
                    f"  mass_vnp ({mode_name}) commit_selftest PASS: mols={len(selftest_mols)}, "
                    f"fast_chem_tier1_native={st_summary['fast_chem_tier1_native']}, "
                    f"s1={st_summary['stage1_candidates_total']:,} ({st_summary['stage1_s']}s), "
                    f"s2={st_summary['stage2_candidates_scored']:,} ({st_summary['stage2_s']}s), "
                    f"reused={st_summary['reused_models']} (dry-run discarded; ranked unchanged)"
                )
                return _finish_noop(commit_selftest=st_summary)
        return _finish_noop()

    # 2. Blind query neutral mass, consensus spectra, hide mask & shared Stage-1 model handles
    t_s1 = time.time()
    log(
        f"  mass_vnp ({mode_name}): Stage-1 over {len(eligible_mols)}/{n_mol} eligible mols "
        f"(lib_gated={n_lib_gated}, fast_chem_tier1_native={has_tier1_native}, "
        f"fast_chem_available={fast_chem_avail}, chunk_size={stage1_chunk_size}, chunks={n_stage1_chunks})"
    )
    allow_lib, hidden_by_mi = _extract_hidden_keys_by_mol(mode_reference, mode_hide, molecules)
    if is_v2:
        all_blind_mq, all_q_cons = build_query_blind_masses_and_consensus(spec, range(n_mol))
        blind_mq = {mi: all_blind_mq[mi] for mi in eligible_mols if mi in all_blind_mq}
        q_cons = {mi: all_q_cons.get(mi, []) for mi in eligible_mols}
        nb_index = _build_blind_neighbor_index(n_mol, all_blind_mq, ranked_rows_by_mol, top_k_pred=E1_TOP_K_PRED)
    else:
        blind_mq, q_cons = build_query_blind_masses_and_consensus(spec, eligible_mols)
        all_q_cons = q_cons
        nb_index = {"masses": np.zeros(0, dtype=np.float64), "mols": [], "preds": []}

    from pipeline.isomer_rank.stage import read_spectra
    spec_rk = mcache.get("ens4_spec")
    if spec_rk is None:
        spec_rk = read_spectra(spectra_path, list(molecules), ranker_columns=True)

    # 3a. Prepare `ens4` rankers & query vectors ONCE (reused from stage run when available!)
    import torch
    use_cuda = torch.cuda.is_available()
    dev_str = "cuda:0" if use_cuda else "cpu"
    mp_cfg = contrastive.lse_v1_params(opts.get("multispec_pool_mode"))
    if mp_cfg["active"]:
        aw_table = contrastive.resolve_adduct_weights(mp_cfg["adduct_weights"])
        eff_lse_tau = mp_cfg["ens4_tau"]
        eff_def_aw = mp_cfg["unknown_adduct_weight"]
    else:
        aw_table = cfg.ranker.get("adduct_weights_table") if cfg.ranker else None
        if aw_table is None and cfg.ranker and cfg.ranker.get("adduct_weights"):
            aw_table = contrastive.resolve_adduct_weights(cfg.ranker["adduct_weights"])
        eff_lse_tau = cfg.ranker.get("lse_tau") if cfg.ranker else None
        eff_def_aw = cfg.ranker.get("unknown_adduct_weight") if cfg.ranker else None

    cached_rankers = mcache.get("ens4_rankers")
    cached_qvecs = mcache.get("ens4_query_vectors")
    loaded_temp_rankers = False
    if cached_rankers:
        rk_models = cached_rankers
        reused_models["ens4"] = True
    elif cfg.ranker and cfg.ranker.get("ranker_files"):
        folder = scorers.checkpoint_folder(ranker)
        files = list(cfg.ranker["ranker_files"])
        shas = list(cfg.ranker.get("ranker_sha256s") or [None] * len(files))
        rk_models = [
            contrastive.Ranker(scorers.resolve_ranker_checkpoint(fn, folder), threads=n_threads, expected_sha256=sha, log=lambda *_: None)
            for fn, sha in zip(files, shas)
        ]
        loaded_temp_rankers = True
    else:
        rk_models = []

    n_ck = len(rk_models)
    q_vecs_list: list[np.ndarray] = []
    if n_ck > 0:
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if cached_qvecs is not None and len(cached_qvecs) == n_ck:
            q_vecs_list = cached_qvecs
        else:
            q_mzs, q_its, q_precs, q_adds, q_insts, q_eners = contrastive.query_inputs(spec_rk)
            for rk in rk_models:
                if use_cuda and not getattr(rk, "_is_cuda", False):
                    rk.model.to(dev_str)
                    rk.device = dev_str
                    rk._is_cuda = True
                qv = rk.embed_spectra(q_mzs, q_its, q_precs, q_adds, q_insts, q_eners)
                q_vecs_list.append(qv)
                if use_cuda:
                    rk.model.to("cpu")
                    rk.device = "cpu"
                    rk._is_cuda = False
            if use_cuda:
                torch.cuda.empty_cache()

    eff_rk_combine = str(opts.get("ranker_combine") or (cfg.ranker or {}).get("ranker_combine") or "zscore_mean")

    # 3b. Prepare `W13-C1` scorer & encode all eligible query spectra ONCE (16 MB for 400 mols)
    w13_scorer = mcache.get("w13c1_scorer")
    loaded_temp_w13 = False
    if w13_scorer is not None:
        reused_models["w13c1"] = True
    elif opts.get("subformula_ranker_file"):
        from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
        w13_scorer = SubformulaRankerScorer(opts["subformula_ranker_file"], device=dev_str)
        loaded_temp_w13 = True

    blind_top1_formula: dict[int, str] = {}
    for mi in eligible_mols:
        rrows = ranked_rows_by_mol.get(mi, ())
        if rrows and rrows[0].get("formula_key") is not None:
            fk0 = int(rrows[0]["formula_key"])
            if fk0 > 0:
                try:
                    blind_top1_formula[mi] = rules.formula_string(rules.unpack_keys(np.array([fk0], dtype=np.uint64))[0])
                except Exception:
                    pass

    mol_specs_w13: dict[int, list[dict[str, Any]]] = defaultdict(list)
    enc_w13: dict[int, dict[str, Any]] = {}
    if w13_scorer is not None:
        smol_s = np.asarray(spec_rk["mol"], dtype=np.int64)
        sadd_s = spec_rk["adduct"]
        sprec_s = np.asarray(spec_rk["precursor_mz"], dtype=np.float64)
        soff_s = np.asarray(spec_rk["off"], dtype=np.int64)
        smz_s = np.asarray(spec_rk["mz"], dtype=np.float64)
        sit_s = np.asarray(spec_rk["it"], dtype=np.float64)
        sener_s = spec_rk.get("energies")
        elig_set = set(eligible_mols)
        for si in range(len(smol_s)):
            mi = int(smol_s[si])
            if mi not in elig_set:
                continue
            p0, p1 = int(soff_s[si]), int(soff_s[si + 1])
            ad_s = str(sadd_s[si]) if sadd_s[si] is not None else ""
            pol_s = "negative" if ad_s.endswith("-") else "positive"
            ce_v = sener_s[si] if (sener_s is not None and si < len(sener_s)) else None
            mol_specs_w13[mi].append({
                "mzs": smz_s[p0:p1],
                "intensities": sit_s[p0:p1],
                "precursor_mz": float(sprec_s[si]),
                "adduct": ad_s,
                "polarity": pol_s,
                "collision_energy_ev": ce_v,
            })
        if use_cuda and str(w13_scorer.device) == "cpu":
            w13_scorer.model.to(dev_str)
            w13_scorer.device = torch.device(dev_str)
        enc_w13 = w13_scorer.encode_molecule_spectra(
            mol_specs_w13,
            blind_top1_formula,
            infer_missing_adduct=True,
            adduct_weights_table=(str(mp_cfg["adduct_weights"]) if mp_cfg["active"] else None),
            unknown_adduct_weight=(float(mp_cfg["unknown_adduct_weight"]) if mp_cfg["active"] else None),
        )
        if use_cuda:
            w13_scorer.model.to("cpu")
            w13_scorer.device = torch.device("cpu")
            torch.cuda.empty_cache()

    # 3c. Chunked Stage-1 (`<= stage1_chunk_size` mols per chunk, one ens4 checkpoint at a time -> <0.5 GB peak RAM!)
    s2_rows: list[dict[str, Any]] = []
    n_tot = 0
    n_e1_tot = 0
    n_e3_tot = 0
    pre_cap = max(100, 2 * k_stage2)
    w1_e, w1_h, w1_p, w1_l, w1_n = STAGE1_WEIGHTS
    fp_bs = 2048
    e1_mol_cache: dict[str, tuple[Any, np.ndarray | None]] = {}

    enum_workers = min(4, n_procs)
    enum_pool = None
    asset_dir = assets.get("dir") if isinstance(assets, Mapping) else None
    if len(eligible_mols) >= 16 and enum_workers > 1 and _can_spawn() and asset_dir and Path(str(asset_dir)).is_dir():
        try:
            ctx = mp.get_context("spawn")
            enum_pool = ctx.Pool(enum_workers, initializer=_init_spawn_enum_worker, initargs=(str(asset_dir), bool(allow_lib), bool(use_u2)))
        except Exception:
            enum_pool = None

    try:
        for ch_idx in range(n_stage1_chunks):
            t_ch = time.time()
            chunk_mols = eligible_mols[ch_idx * stage1_chunk_size : (ch_idx + 1) * stage1_chunk_size]
            if is_v2:
                e2_by_mol, e3_lib_by_mol, e3_coco_by_mol = enumerate_v2_eligible_molecules(
                    chunk_mols, blind_mq, q_cons, allow_lib, hidden_by_mi, assets,
                    workers=enum_workers, errors_out=enum_error_mols, enum_pool=enum_pool, use_u2=use_u2,
                )
                e1_by_mol: dict[int, dict[str, dict[str, Any]]] = {}
                for mi in chunk_mols:
                    if mi in blind_mq:
                        try:
                            e1_by_mol[mi] = _enumerate_e1_batch_nb_one_mol(
                                mi, float(blind_mq[mi]), q_cons.get(mi, []),
                                nb_index, all_q_cons, assets["rxn_logodds"], molecules, e1_mol_cache,
                                hidden_keys=hidden_by_mi.get(mi, frozenset()),
                            )
                        except Exception:
                            enum_error_mols.append(int(mi))
                e3_by_mol: dict[int, dict[str, dict[str, Any]]] = {}
                if assets.get("cascades_2step") and (e3_lib_by_mol or e3_coco_by_mol):
                    qp_to_score: dict[tuple[int, int], float] = {}
                    if e3_coco_by_mol and n_ck > 0:
                        qp_pairs = sorted({(mi, int(pidx)) for mi, lst in e3_coco_by_mol.items() for _cid, pidx in lst})
                        if qp_pairs:
                            coco_pidx_list = sorted({pidx for _mi, pidx in qp_pairs})
                            pidx_to_u = {pidx: i for i, pidx in enumerate(coco_pidx_list)}
                            c_row_m = np.array([mi for mi, _p in qp_pairs], dtype=np.int64)
                            c_row_u = np.array([pidx_to_u[p] for _mi, p in qp_pairs], dtype=np.int64)
                            p_smi_arr = assets["p_smi"]
                            coco_smis = [p_smi_arr[p] for p in coco_pidx_list]
                            ce_lens, ce_idx, ce_cnt = _featurize_ens4_only_safe(coco_smis, n_threads=n_threads)
                            ce_ok = ce_lens >= 0
                            ce_off = np.r_[0, np.cumsum(np.maximum(ce_lens, 0))]
                            n_cu = len(coco_smis)
                            c_raw_ckpt = np.full((n_ck, len(qp_pairs)), np.nan, dtype=np.float64)
                            emb_dim = int(q_vecs_list[0].shape[1])
                            for ci, rk in enumerate(rk_models):
                                if use_cuda and not getattr(rk, "_is_cuda", False):
                                    rk.model.to(dev_str)
                                    rk.device = dev_str
                                    rk._is_cuda = True
                                emb_c = np.full((n_cu, emb_dim), np.nan, dtype=np.float32)
                                for s0 in range(0, n_cu, fp_bs):
                                    s1 = min(s0 + fp_bs, n_cu)
                                    dense = densify_ens4_raw(ce_off, ce_idx, ce_cnt, s0, s1)
                                    emb_c[s0:s1] = rk.embed_dense(dense, batch_size=(s1 - s0))
                                if not ce_ok.all():
                                    emb_c[~ce_ok, :] = np.nan
                                if use_cuda:
                                    rk.model.to("cpu")
                                    rk.device = "cpu"
                                    rk._is_cuda = False
                                c_raw_ckpt[ci] = _pool_ens4_single_ckpt(
                                    emb_c, q_vecs_list[ci], spec_rk, c_row_m, c_row_u, aw_table, eff_lse_tau, eff_def_aw,
                                )
                                del emb_c
                            if use_cuda:
                                torch.cuda.empty_cache()
                            c_ens4 = combine_stage1_ens4_cosines(c_raw_ckpt, c_row_m, mode=eff_rk_combine)
                            qp_to_score = {
                                (int(mi), int(pidx)): float(sc)
                                for (mi, pidx), sc in zip(qp_pairs, c_ens4.tolist())
                                if math.isfinite(float(sc))
                            }
                    for mi in chunk_mols:
                        if mi not in blind_mq:
                            continue
                        merged_t: dict[tuple[int, int], float] = {}
                        for cid, pidx, ps_v in e3_lib_by_mol.get(mi, ()):
                            k = (int(cid), int(pidx))
                            if k not in merged_t or ps_v > merged_t[k]:
                                merged_t[k] = float(ps_v)
                        coco_m = e3_coco_by_mol.get(mi)
                        if coco_m:
                            by_cid: dict[int, list[tuple[float, int]]] = defaultdict(list)
                            for cid, pidx in coco_m:
                                sc = qp_to_score.get((mi, int(pidx)), 0.0 if n_ck == 0 else float("nan"))
                                if math.isfinite(sc):
                                    by_cid[int(cid)].append((sc, int(pidx)))
                            top_c: list[tuple[float, int, int]] = []
                            for cid, lst in by_cid.items():
                                lst.sort(key=lambda x: (-x[0], x[1]))
                                for sc, pidx in lst[:E3_K_COCO_PER_DELTA]:
                                    top_c.append((sc, cid, pidx))
                            top_c.sort(key=lambda x: (-x[0], x[1], x[2]))
                            for _sc, cid, pidx in top_c[:E3_K_COCO_MAX_PER_QUERY]:
                                merged_t.setdefault((cid, pidx), 0.0)
                        if merged_t:
                            ptasks = [(cid, pidx, ps_v) for (cid, pidx), ps_v in sorted(merged_t.items())]
                            try:
                                e3_by_mol[mi] = _enumerate_e3_2step_for_mol(mi, float(blind_mq[mi]), ptasks, assets)
                            except Exception:
                                enum_error_mols.append(int(mi))
                enum_rows, n_e1_ch, n_e3_ch = _merge_v2_chunk_candidates(chunk_mols, e2_by_mol, e1_by_mol, e3_by_mol)
                n_e1_tot += n_e1_ch
                n_e3_tot += n_e3_ch
            else:
                enum_rows = enumerate_eligible_molecules(
                    chunk_mols, blind_mq, q_cons, allow_lib, hidden_by_mi, assets,
                    workers=enum_workers, errors_out=enum_error_mols, enum_pool=enum_pool,
                )
            n_ch = len(enum_rows)
            if n_ch == 0:
                continue
            n_tot += n_ch

            row_mol = np.array([int(r["mol_idx"]) for r in enum_rows], dtype=np.int64)
            row_ps = np.array([float(r["ps_modcos"]) for r in enum_rows], dtype=np.float64)
            row_lo = np.array([float(r["best_logodds"]) for r in enum_rows], dtype=np.float64)
            row_l1n = np.log1p(np.array([float(r["n_par"]) for r in enum_rows], dtype=np.float64))

            uniq_smis, row_uid = np.unique(np.asarray([str(r["smiles"]) for r in enum_rows], dtype=object), return_inverse=True)
            uniq_list = uniq_smis.tolist()
            n_uniq = len(uniq_list)

            # Featurize unique chunk SMILES once for BOTH ens4 and W13-C1 H1
            e_lens, e_idx, e_cnt, fp_packed, fp_ok = _featurize_stage1_safe(uniq_list, n_threads=n_threads)
            e_ok = e_lens >= 0
            e_off = np.r_[0, np.cumsum(np.maximum(e_lens, 0))]

            # Embed ONE ens4 checkpoint at a time (only (n_uniq, D) float32 resident!) matching step3 raw counts!
            raw_ens4_ckpt = np.full((max(1, n_ck), n_ch), np.nan, dtype=np.float64)
            if n_ck > 0:
                emb_dim = int(q_vecs_list[0].shape[1])
                for ci, rk in enumerate(rk_models):
                    if use_cuda and not getattr(rk, "_is_cuda", False):
                        rk.model.to(dev_str)
                        rk.device = dev_str
                        rk._is_cuda = True
                    emb_c = np.full((n_uniq, emb_dim), np.nan, dtype=np.float32)
                    for s0 in range(0, n_uniq, fp_bs):
                        s1 = min(s0 + fp_bs, n_uniq)
                        dense = densify_ens4_raw(e_off, e_idx, e_cnt, s0, s1)
                        emb_c[s0:s1] = rk.embed_dense(dense, batch_size=(s1 - s0))
                    if not e_ok.all():
                        emb_c[~e_ok, :] = np.nan
                    if use_cuda:
                        rk.model.to("cpu")
                        rk.device = "cpu"
                        rk._is_cuda = False
                    raw_ens4_ckpt[ci] = _pool_ens4_single_ckpt(
                        emb_c, q_vecs_list[ci], spec_rk, row_mol, row_uid, aw_table, eff_lse_tau, eff_def_aw,
                    )
                    del emb_c
                if use_cuda:
                    torch.cuda.empty_cache()

            raw_ens4 = (
                combine_stage1_ens4_cosines(raw_ens4_ckpt, row_mol, mode=eff_rk_combine)
                if n_ck > 0
                else np.zeros(n_ch, dtype=np.float64)
            )

            # W13-C1 H1 scores from pre-encoded query logits
            raw_h1_s1 = np.zeros(n_ch, dtype=np.float64)
            if enc_w13:
                ord_r = np.argsort(row_mol, kind="mergesort")
                rm_s = row_mol[ord_r]
                cuts = np.flatnonzero(np.r_[True, rm_s[1:] != rm_s[:-1], True])
                for a, b in zip(cuts[:-1], cuts[1:]):
                    rr = ord_r[a:b]
                    mi = int(rm_s[a])
                    item = enc_w13.get(mi)
                    if item is None:
                        continue
                    fp_log = np.asarray(item["mean_fp_logits"], dtype=np.float64)
                    if fp_log.shape == (5286,) and np.isfinite(fp_log).all():
                        uids = row_uid[rr]
                        sc_h1 = _score_fp5286_safe(fp_packed[uids], fp_log, n_threads=1)
                        ok_u = fp_ok[uids]
                        raw_h1_s1[rr] = np.where(ok_u, sc_h1, np.nan)

            # Stage-1 composite score (strictly per-molecule -> chunking is 0.0 bit-exact identical!)
            z_ens4 = _zscore_within_mol(raw_ens4, row_mol)
            z_h1_s1 = _zscore_within_mol(raw_h1_s1, row_mol)
            if is_v2:
                v2_w = (
                    V2_U3B2_STAGE1_WEIGHTS
                    if use_u3_b2
                    else (V2_U2_STAGE1_WEIGHTS if use_u2 else V2_STAGE1_WEIGHTS)
                )
                r_lo1 = np.where(row_lo > -9.0, row_lo, 0.0)
                r_nt0 = np.array([float(r["n_par_t0"]) for r in enum_rows], dtype=np.float64)
                r_nt1 = np.array([float(r["n_par_t1"]) for r in enum_rows], dtype=np.float64)
                r_ne1 = np.array([float(r["n_par_e1"]) for r in enum_rows], dtype=np.float64)
                r_bmc = np.array([float(r["batch_ps_modcos"]) for r in enum_rows], dtype=np.float64)
                r_ps3 = np.array([float(r["ps_2step"]) for r in enum_rows], dtype=np.float64)
                r_lo3_raw = np.array([float(r["lo_2step"]) for r in enum_rows], dtype=np.float64)
                r_lo3 = np.where(r_lo3_raw > -9.0, np.clip(r_lo3_raw, -4.0, 6.0), 0.0)
                r_ne3 = np.array([float(r["n_par_e3"]) for r in enum_rows], dtype=np.float64)
                score_s1 = (
                    v2_w[0] * z_ens4
                    + v2_w[1] * z_h1_s1
                    + v2_w[2] * row_ps
                    + v2_w[3] * r_lo1
                    + v2_w[4] * np.log1p(r_nt0)
                    + v2_w[5] * np.log1p(r_nt1)
                    + v2_w[6] * (r_nt0 > 0.0).astype(np.float64)
                    + v2_w[7] * r_bmc
                    + v2_w[8] * np.log1p(r_ne1)
                    + v2_w[9] * r_ps3
                    + v2_w[10] * r_lo3
                    + v2_w[11] * np.log1p(r_ne3)
                    + v2_w[12] * ((r_nt0 + r_nt1 + r_ne1) > 0.0).astype(np.float64)
                )
                if use_u2:
                    r_vng67 = np.array([1.0 if bool(r.get("any_vng67", True)) else 0.0 for r in enum_rows], dtype=np.float64)
                    score_s1 = score_s1 + v2_w[13] * r_vng67
            else:
                score_s1 = w1_e * z_ens4 + w1_h * z_h1_s1 + w1_p * row_ps + w1_l * row_lo + w1_n * row_l1n

            pre_rows_by_mol: dict[int, list[int]] = {}
            pre_uid_set: set[int] = set()
            ord_r = np.argsort(row_mol, kind="mergesort")
            rm_s = row_mol[ord_r]
            cuts = np.flatnonzero(np.r_[True, rm_s[1:] != rm_s[:-1], True])
            for a, b in zip(cuts[:-1], cuts[1:]):
                rr = ord_r[a:b]
                mi = int(rm_s[a])
                sc_m = score_s1[rr]
                top_loc = np.argsort(-sc_m, kind="mergesort")[:pre_cap]
                chosen = rr[top_loc].tolist()
                pre_rows_by_mol[mi] = chosen
                pre_uid_set.update(int(row_uid[idx]) for idx in chosen)

            pre_uids = sorted(pre_uid_set)
            ck_list = _batch_competition_keys_safe([uniq_list[u] for u in pre_uids], n_threads=n_threads)
            uid_to_ck = {u: ck for u, ck in zip(pre_uids, ck_list) if ck}

            n_added_ch = 0
            for mi, chosen in pre_rows_by_mol.items():
                seen_ck: set[str] = set()
                m_cands: list[dict[str, Any]] = []
                for idx in chosen:
                    ck = uid_to_ck.get(int(row_uid[idx]))
                    if not ck or ck in seen_ck:
                        continue
                    seen_ck.add(ck)
                    rec = dict(enum_rows[idx])
                    rec["comp_key"] = ck
                    rec["score_s1"] = float(score_s1[idx])
                    rec["rk_parts"] = [float(raw_ens4_ckpt[ci, idx]) for ci in range(n_ck)]
                    m_cands.append(rec)
                    if len(m_cands) >= k_stage2:
                        break
                excl_m = set(sl_keys_by_mol.get(mi, set())) | {str(r["key"]) for r in ranked_rows_by_mol.get(mi, ())}
                if any(c["comp_key"] not in excl_m for c in m_cands):
                    s2_rows.extend(m_cands)
                    n_added_ch += len(m_cands)

            if n_stage1_chunks > 1:
                log(
                    f"    mass_vnp S1 chunk {ch_idx + 1}/{n_stage1_chunks}: mols={len(chunk_mols)}, "
                    f"s1_rows={n_ch:,}, uniq_smis={n_uniq:,}, s2_added={n_added_ch} ({time.time() - t_ch:.1f}s)"
                )
            del enum_rows, row_mol, row_ps, row_lo, row_l1n, uniq_smis, row_uid, uniq_list
            del e_lens, e_idx, e_cnt, fp_packed, fp_ok, e_ok, e_off, raw_ens4_ckpt, raw_ens4, raw_h1_s1
            gc.collect()
    finally:
        if enum_pool is not None:
            enum_pool.close()
            enum_pool.join()
        if loaded_temp_rankers:
            del rk_models

    stage1_s = time.time() - t_s1
    if not s2_rows:
        if loaded_temp_w13:
            del w13_scorer
        return _finish_noop(stage1_s=stage1_s, n_s1=n_tot, n_s2=0, n_e1=n_e1_tot, n_e3=n_e3_tot)

    # 4. Stage-2 Full Common-Channel Neural Verifier Scoring (`<= k_stage2` per molecule)
    t_s2 = time.time()
    n_s2 = len(s2_rows)
    s2_mol = np.array([int(r["mol_idx"]) for r in s2_rows], dtype=np.int64)
    s2_smis = [str(r["smiles"]) for r in s2_rows]
    s2_mids = [str(molecules[int(m)]) for m in s2_mol.tolist()]
    s2_short = np.arange(n_s2, dtype=np.int64)

    # 4a. GLACIER v2 (pos + neg, hybrid; also extract g2_cos & g2_ent for W27A C1 modes at 0 extra cost)
    g2_cos_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    g2_ent_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    if use_c1:
        g2_s2, g2_cos_s2, g2_ent_s2 = _glacier_score_virtuals(
            virt_rows=s2_rows, spec_rk=spec_rk, opts=opts, eff_neg_null_energy=eff_neg_null_energy,
            model_cache=mcache, threads=n_threads, processes=n_procs, log=log, return_components=True,
        )
    else:
        g2_s2 = _glacier_score_virtuals(
            virt_rows=s2_rows, spec_rk=spec_rk, opts=opts, eff_neg_null_energy=eff_neg_null_energy,
            model_cache=mcache, threads=n_threads, processes=n_procs, log=log,
        )
    if opts.get("glacier_pos_checkpoint") and ("glacier_model", str(Path(opts["glacier_pos_checkpoint"]).resolve())) in mcache:
        reused_models["glacier_pos"] = True
    if opts.get("glacier_neg_checkpoint") and ("glacier_model", str(Path(opts["glacier_neg_checkpoint"]).resolve())) in mcache:
        reused_models["glacier_neg"] = True

    # 4b. FIORA-timsTOF v2 (`hybrid`, `max_spectra=16`, `alpha=0.14`) — reusing loaded model or ensemble handle!
    fiora_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    fiora_ent_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    fiora_cos_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    fiora_alpha = float(opts.get("fiora_v2_weight") or 0.0)
    if opts.get("fiora_v2_checkpoint") and fiora_alpha > 0.0:
        from pipeline.fiora_timstof import prod_scorer as fiora_prod

        fiora_metric = str(opts.get("fiora_v2_metric") or "hybrid")
        fiora_max_spec = int(opts.get("fiora_v2_max_spectra") or 16)
        q_by_mol_fiora = mcache.get("fiora_v2_query_by_mol")
        if q_by_mol_fiora is None:
            q_by_mol_fiora = fiora_prod.load_query_spectra_by_mol(Path(spectra_path), list(molecules), max_spectra=fiora_max_spec)
        cached_fiora = mcache.get("fiora_v2_model")
        if cached_fiora is not None:
            f_model = cached_fiora
            reused_models["fiora_v2"] = True
            f_dev = torch.device(dev_str)
            f_model.to(f_dev)
            f_res = fiora_prod.score_fiora_bundle_queries(
                f_model, s2_smis, s2_mids, q_by_mol_fiora,
                device=f_dev, batch_size=256, n_proc=min(4, n_procs),
            )
            if use_cuda:
                f_model.to("cpu")
                torch.cuda.empty_cache()
            cnt_f = np.asarray(f_res["n_scored_spectra"], dtype=np.int32)
            fiora_s2 = np.where(cnt_f > 0, np.asarray(f_res[fiora_metric], dtype=np.float64), np.nan)
            fiora_ent_s2 = np.where(cnt_f > 0, np.asarray(f_res["entropy"], dtype=np.float64), np.nan)
            fiora_cos_s2 = np.where(cnt_f > 0, np.asarray(f_res["cosine"], dtype=np.float64), np.nan)
        elif use_c1:
            f_dev = torch.device(dev_str)
            f_model, _ = fiora_prod.load_fiora_bundle(Path(opts["fiora_v2_checkpoint"]), device=f_dev)
            f_res = fiora_prod.score_fiora_bundle_queries(
                f_model, s2_smis, s2_mids, q_by_mol_fiora,
                device=f_dev, batch_size=256, n_proc=min(4, n_procs),
            )
            del f_model
            if use_cuda:
                torch.cuda.empty_cache()
            cnt_f = np.asarray(f_res["n_scored_spectra"], dtype=np.int32)
            fiora_s2 = np.where(cnt_f > 0, np.asarray(f_res[fiora_metric], dtype=np.float64), np.nan)
            fiora_ent_s2 = np.where(cnt_f > 0, np.asarray(f_res["entropy"], dtype=np.float64), np.nan)
            fiora_cos_s2 = np.where(cnt_f > 0, np.asarray(f_res["cosine"], dtype=np.float64), np.nan)
        else:
            val_f, cnt_f, _ = fiora_prod._score_shortlist_rows(
                Path(opts["fiora_v2_checkpoint"]), s2_smis, s2_mids, q_by_mol_fiora,
                metric=fiora_metric, batch_size=256, n_proc=min(4, n_procs),
            )
            fiora_s2 = np.where(cnt_f > 0, val_f, np.nan)

    # 4c. FLARE v1 + FLARE v2 (`combined`, `lse_v1`, `formate_equal`) — reusing loaded models!
    fl1_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    fl2_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    fl1_ckpt = opts.get("flare_checkpoint")
    fl2_ckpt = opts.get("flare_v2_checkpoint")
    if fl1_ckpt is not None or fl2_ckpt is not None:
        from pipeline.flare import scorer as flare_scorer

        fl_mode = str(opts.get("flare_mode") or "combined")
        fl_col = "flare_maxsim" if fl_mode == "maxsim" else "flare_score"
        fl_ckpts = []
        fl_aws = []
        fl_taus = []
        fl_tags = []
        if fl1_ckpt is not None:
            fl_ckpts.append(fl1_ckpt)
            fl_aws.append(mp_cfg["adduct_weights"] if mp_cfg["active"] else opts.get("flare_adduct_weights"))
            fl_taus.append(mp_cfg["flare_v1_tau"] if mp_cfg["active"] else None)
            fl_tags.append("fl1")
            if ("flare_model", str(Path(fl1_ckpt).resolve())) in mcache:
                reused_models["flare_v1"] = True
        if fl2_ckpt is not None:
            fl_ckpts.append(fl2_ckpt)
            fl_aws.append(mp_cfg["adduct_weights"] if mp_cfg["active"] else opts.get("flare_v2_adduct_weights"))
            fl_taus.append(mp_cfg["flare_v2_tau"] if mp_cfg["active"] else None)
            fl_tags.append("fl2")
            if ("flare_model", str(Path(fl2_ckpt).resolve())) in mcache:
                reused_models["flare_v2"] = True

        fl_results = flare_scorer.score_shortlist_multi(
            fl_ckpts, s2_mol, s2_short, s2_smis, spec_rk, n_mol,
            adduct_weights_tables=fl_aws,
            pooling=(cfg.ranker.get("pooling") or "weighted-mean") if cfg.ranker else "weighted-mean",
            lse_taus=fl_taus,
            flare_mode=fl_mode,
            strip_stereo=bool(opts.get("flare_strip_stereo", False)),
            instrument_override=opts.get("flare_instrument_override"),
            threads=n_threads,
            processes=n_procs,
            cache_dir=False,
            model_cache=mcache,
            log=lambda *_: None,
        )
        for tag, res_fl in zip(fl_tags, fl_results):
            if tag == "fl1":
                fl1_s2 = np.asarray(res_fl[fl_col], dtype=np.float64)
            else:
                fl2_s2 = np.asarray(res_fl[fl_col], dtype=np.float64)

    # 4d. W13-C1 (`H1 + H2`, reusing cached SubformulaRankerScorer!)
    w13_h2_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    w13_h1_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    if w13_scorer is not None:
        if use_cuda and str(w13_scorer.device) == "cpu":
            w13_scorer.model.to(dev_str)
            w13_scorer.device = torch.device(dev_str)
        raw_w13 = w13_scorer.score_shortlist(
            mol_short=s2_mol,
            smiles_short=s2_smis,
            mol_spectra=mol_specs_w13,
            n_mol=n_mol,
            mol_formulas=blind_top1_formula,
            per_candidate_formula=True,
            infer_missing_adduct=True,
            adduct_weights_table=(str(mp_cfg["adduct_weights"]) if mp_cfg["active"] else None),
            unknown_adduct_weight=(float(mp_cfg["unknown_adduct_weight"]) if mp_cfg["active"] else None),
        )
        w13_h2_s2 = np.asarray(raw_w13["h2"], dtype=np.float64)
        w13_h1_s2 = np.asarray(raw_w13["h1_bce"], dtype=np.float64)
        if use_cuda:
            w13_scorer.model.to("cpu")
            w13_scorer.device = torch.device("cpu")
            torch.cuda.empty_cache()
        if loaded_temp_w13:
            del w13_scorer

    # 4e. F7-AnaCross (2-seed, `lse_v1`, reusing `bdn_cache["orth_anacross"]` — zero reloads!)
    ana_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    if opts.get("anacross_checkpoints") and float(opts.get("anacross_weight") or 0.0) > 0.0 and mode_reference is not None:
        from pipeline.isomer_rank.reference import Reference
        from pipeline.orth_anacross import prod_scorer as ana_prod

        ref_obj = mode_reference if isinstance(mode_reference, Reference) else Reference(mode_reference)
        ac_cache = (bdn_cache if bdn_cache is not None else {}).setdefault(ana_prod.CACHE_KEY, {})
        if "ckpts" in ac_cache and "reference_side" in ac_cache:
            reused_models["anacross"] = True
        ckpts_ac = ana_prod.load_checkpoints(ac_cache, opts["anacross_checkpoints"], log=lambda *_: None)
        ref_side = ana_prod.load_reference_side(
            ac_cache, ref_obj, opts["anacross_ref_structs"], opts.get("anacross_ref_meta"), log=lambda *_: None,
        )
        mols_str = [str(m) for m in molecules]
        qspecs_ac = ana_prod.read_query_spectra(ac_cache, spectra_path, mols_str)
        hides_ac, _ = ana_prod.read_hides(ac_cache, mode_hide, ref_obj, mols_str)
        cc_ac = ana_prod.candidate_chemistry(ac_cache, s2_smis, n_procs)
        ctx_ac = ana_prod.build_contexts(
            ref_side=ref_side,
            cand_chem=cc_ac,
            smiles_short=np.asarray(s2_smis, dtype=object),
            short=s2_short,
            mol=s2_mol,
            keys_short=np.asarray([str(r["comp_key"]) for r in s2_rows], dtype=object),
            formula_short=np.array([int(r["formula_key"]) for r in s2_rows], dtype=np.uint64),
            molecules=molecules,
            qspecs_of=qspecs_ac,
            hides=hides_ac,
            n_proc=n_procs,
        )
        B_ac = ctx_ac["B"]
        z_ac = None
        if len(B_ac.jobs):
            st_ac, sinfo_ac = B_ac.stores(ctx_ac["qspecs"], chem_cache=ref_side["rel_chem"])
            uq_ac, uc_ac, ju_ac = B_ac.unit_arrays()
            if sinfo_ac["n_relative_entries"]:
                z_ac, _ = ana_prod.score_jobs(ckpts_ac, st_ac, uq_ac, uc_ac, ju_ac, device=dev_str)
            del st_ac, uq_ac, uc_ac, ju_ac
        pot_ac, cov_ac = ana_prod.row_potentials(
            ctx_ac, z_ac, len(s2_short), multispec_pool_mode=str(opts.get("multispec_pool_mode") or "linear"),
        )
        ana_s2 = np.where(cov_ac, pot_ac, np.nan)

    # 5. Exact DB-Anchor Alignment + Frozen Stage-2 Reranking
    if combiner_v2_cfg is not None and cv2_new_sp_short is not None and short is not None:
        anchors, key_to_cv2 = build_runtime_db_anchors(
            combiner_v2_cfg=combiner_v2_cfg,
            mol=mol,
            short=short_arr,
            keys_all=keys_list,
            n_mol=n_mol,
            spec=spec,
            per_ckpt_cos=per_ckpt_cos,
            raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
            raw_glacier_before_iceberg=raw_glacier_before_iceberg,
            raw_fiora_v2_short=raw_fiora_v2_short,
            raw_fl_v1_short=raw_fl_v1_short,
            raw_fl_v2_short=raw_fl_v2_short,
            raw_ice_short=raw_ice_short,
            cv2_new_sp_short=cv2_new_sp_short,
            fiora_alpha=fiora_alpha,
        )
    else:
        anchors, key_to_cv2 = {}, {}

    s_neural_s2 = np.full(n_s2, np.nan, dtype=np.float64)
    for i, r in enumerate(s2_rows):
        mi = int(r["mol_idx"])
        anc = anchors.get(mi)
        if anc is not None and combiner_v2_cfg is not None:
            s_neural_s2[i] = align_single_virtual_to_db_anchor(
                r["rk_parts"], float(g2_s2[i]), float(fiora_s2[i]), float(fl1_s2[i]), float(fl2_s2[i]),
                anc, combiner_v2_cfg, fiora_alpha=fiora_alpha,
            )
        else:
            # Fallback for reduced/synthetic configs without combiner_v2
            rk_m = float(np.nanmean(r["rk_parts"])) if r["rk_parts"] else 0.0
            s_neural_s2[i] = rk_m

    ps_s2 = np.array([float(r["ps_modcos"]) for r in s2_rows], dtype=np.float64)
    lo_s2 = np.array([float(r["best_logodds"]) for r in s2_rows], dtype=np.float64)

    if use_c1:
        rk_mean_s2 = np.array(
            [
                float(np.mean(fin_p))
                if (fin_p := [float(x) for x in (r.get("rk_parts") or ()) if math.isfinite(float(x))])
                else float("nan")
                for r in s2_rows
            ],
            dtype=np.float64,
        )
        ppm_s2 = np.array([float(r.get("mass_err_ppm", float("nan"))) for r in s2_rows], dtype=np.float64)
        nt0_s2 = np.array([float(r.get("n_par_t0", 0)) for r in s2_rows], dtype=np.float64)
        nt1_s2 = np.array([float(r.get("n_par_t1", 0)) for r in s2_rows], dtype=np.float64)
        ne1_s2 = np.array([float(r.get("n_par_e1", 0)) for r in s2_rows], dtype=np.float64)
        bmc_s2 = np.array([float(r.get("batch_ps_modcos", 0.0)) for r in s2_rows], dtype=np.float64)
        lo3_raw_s2 = np.array([float(r.get("lo_2step", -10.0)) for r in s2_rows], dtype=np.float64)
        ne3_s2 = np.array([float(r.get("n_par_e3", 0)) for r in s2_rows], dtype=np.float64)
        score_p2 = score_stage2_c1_centered(
            s_neural=s_neural_s2,
            rk_mean=rk_mean_s2,
            g2_ent=g2_ent_s2,
            g2_cos=g2_cos_s2,
            fiora_ent=fiora_ent_s2,
            fiora_cos=fiora_cos_s2,
            fl1=fl1_s2,
            fl2=fl2_s2,
            w13_h2=w13_h2_s2,
            w13_h1=w13_h1_s2,
            ana=ana_s2,
            mass_err_ppm=ppm_s2,
            ps_modcos=ps_s2,
            batch_ps_modcos=bmc_s2,
            best_logodds=lo_s2,
            n_par_t0=nt0_s2,
            n_par_t1=nt1_s2,
            n_par_e1=ne1_s2,
            lo_2step=lo3_raw_s2,
            n_par_e3=ne3_s2,
            mol_ids=s2_mol,
            weights=(V2_U3B2_C1_STAGE2_WEIGHTS if use_u3_b2 else V2_U2_C1_STAGE2_WEIGHTS),
        )
    elif is_v2:
        z_cv2 = _zscore_within_mol(s_neural_s2, s2_mol)
        z_h2 = _zscore_within_mol(w13_h2_s2, s2_mol)
        z_h1 = _zscore_within_mol(w13_h1_s2, s2_mol)
        z_ana = _zscore_within_mol(ana_s2, s2_mol)
        w2 = V2_U2_STAGE2_WEIGHTS if use_u2 else V2_STAGE2_WEIGHTS
        lo1_s2 = np.where(lo_s2 > -9.0, lo_s2, 0.0)
        nt0_s2 = np.array([float(r.get("n_par_t0", 0)) for r in s2_rows], dtype=np.float64)
        nt1_s2 = np.array([float(r.get("n_par_t1", 0)) for r in s2_rows], dtype=np.float64)
        ne1_s2 = np.array([float(r.get("n_par_e1", 0)) for r in s2_rows], dtype=np.float64)
        bmc_s2 = np.array([float(r.get("batch_ps_modcos", 0.0)) for r in s2_rows], dtype=np.float64)
        ps3_s2 = np.array([float(r.get("ps_2step", 0.0)) for r in s2_rows], dtype=np.float64)
        lo3_raw_s2 = np.array([float(r.get("lo_2step", -10.0)) for r in s2_rows], dtype=np.float64)
        lo3_s2 = np.where(lo3_raw_s2 > -9.0, np.clip(lo3_raw_s2, -4.0, 6.0), 0.0)
        ne3_s2 = np.array([float(r.get("n_par_e3", 0)) for r in s2_rows], dtype=np.float64)
        score_p2 = (
            w2[0] * z_cv2
            + w2[1] * z_h2
            + w2[2] * z_h1
            + w2[3] * z_ana
            + w2[4] * ps_s2
            + w2[5] * lo1_s2
            + w2[6] * np.log1p(nt0_s2)
            + w2[7] * np.log1p(nt1_s2)
            + w2[8] * (nt0_s2 > 0.0).astype(np.float64)
            + w2[9] * bmc_s2
            + w2[10] * np.log1p(ne1_s2)
            + w2[11] * ps3_s2
            + w2[12] * lo3_s2
            + w2[13] * np.log1p(ne3_s2)
            + w2[14] * ((nt0_s2 + nt1_s2 + ne1_s2) > 0.0).astype(np.float64)
        )
        if use_u2:
            vng67_s2 = np.array([1.0 if bool(r.get("any_vng67", True)) else 0.0 for r in s2_rows], dtype=np.float64)
            score_p2 = score_p2 + w2[15] * vng67_s2
    else:
        z_cv2 = _zscore_within_mol(s_neural_s2, s2_mol)
        z_h2 = _zscore_within_mol(w13_h2_s2, s2_mol)
        z_h1 = _zscore_within_mol(w13_h1_s2, s2_mol)
        z_ana = _zscore_within_mol(ana_s2, s2_mol)
        l1n_s2 = np.log1p(np.array([float(r["n_par"]) for r in s2_rows], dtype=np.float64))
        w_cv, w_h2, w_h1, w_an, w_ps, w_lo, w_np = STAGE2_WEIGHTS
        score_p2 = (
            w_cv * z_cv2 + w_h2 * z_h2 + w_h1 * z_h1 + w_an * z_ana
            + w_ps * ps_s2 + w_lo * lo_s2 + w_np * l1n_s2
        )

    virt_by_mol: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(s2_rows):
        if not math.isfinite(float(s_neural_s2[i])) or not math.isfinite(float(score_p2[i])):
            continue
        rec = dict(r)
        rec["s_neural_virt"] = float(s_neural_s2[i])
        rec["score_p2"] = float(score_p2[i])
        rec["g2_hybrid"] = float(g2_s2[i]) if math.isfinite(float(g2_s2[i])) else float("nan")
        rec["fiora_hybrid"] = float(fiora_s2[i]) if math.isfinite(float(fiora_s2[i])) else float("nan")
        if use_c1:
            rec["g2_cos"] = float(g2_cos_s2[i]) if math.isfinite(float(g2_cos_s2[i])) else float("nan")
            rec["g2_ent"] = float(g2_ent_s2[i]) if math.isfinite(float(g2_ent_s2[i])) else float("nan")
            rec["fiora_entropy"] = float(fiora_ent_s2[i]) if math.isfinite(float(fiora_ent_s2[i])) else float("nan")
            rec["fiora_cosine"] = float(fiora_cos_s2[i]) if math.isfinite(float(fiora_cos_s2[i])) else float("nan")
        virt_by_mol[int(r["mol_idx"])].append(rec)

    c1_health: dict[str, Any] | None = None
    if use_c1:
        c1_health = {
            "n_s2": int(n_s2),
            "g2_cos_finite": int(np.isfinite(g2_cos_s2).sum()),
            "g2_ent_finite": int(np.isfinite(g2_ent_s2).sum()),
            "fiora_entropy_finite": int(np.isfinite(fiora_ent_s2).sum()),
            "fiora_cosine_finite": int(np.isfinite(fiora_cos_s2).sum()),
            "score_p2_finite": int(np.isfinite(score_p2).sum()),
            "db_g2_finite_slots": 0,
            "db_fiora_finite_slots": 0,
            "db_top_slots": 0,
            "r1_gap_p2_finite_mols": 0,
            "r1_gap_p2_max": None,
        }

    stage2_s = time.time() - t_s2

    # 6. Placement (strict KEEP1 or calibrated Rank-1) & Rebuild `ranked.parquet` / `molecules.parquet`
    out_rows: list[dict[str, Any]] = []
    new_n_written: dict[str, int] = {}
    mols_inserted = 0
    total_inserted = 0
    ins_r1 = 0
    ins_r2 = 0
    ins_r3 = 0
    ins_tail = 0
    n_r1_swaps = 0
    rank1_ok = True

    for mi, mid in enumerate(molecules):
        db_rows = ranked_rows_by_mol.get(mi, [])
        if not db_rows:
            continue
        db_rows.sort(key=lambda r: int(r["rank"]))
        pre_top1_key = str(db_rows[0]["key"])
        db_keys = [str(r["key"]) for r in db_rows]
        kmap_m = key_to_cv2.get(mi, {})
        db_neural = [float(kmap_m.get(k, float("nan"))) for k in db_keys]
        vcands = virt_by_mol.get(mi, ())
        use_matched_m = use_sufmax and (matched_g2_w != 0.0 or matched_fi_w != 0.0)
        if use_matched_m:
            anc_m = anchors.get(mi) or {}
            kmap_g2_m = anc_m.get("key_to_g2") or {}
            kmap_fi_m = anc_m.get("key_to_fiora") or {}
            db_g2_m: list[float] | None = [float(kmap_g2_m.get(k, float("nan"))) for k in db_keys]
            db_fi_m: list[float] | None = [float(kmap_fi_m.get(k, float("nan"))) for k in db_keys]
            if c1_health is not None and vcands:
                top_lim = min(len(db_keys), MAX_GUESSES)
                c1_health["db_top_slots"] += top_lim
                c1_health["db_g2_finite_slots"] += sum(1 for x in db_g2_m[:top_lim] if math.isfinite(x))
                c1_health["db_fiora_finite_slots"] += sum(1 for x in db_fi_m[:top_lim] if math.isfinite(x))
        else:
            db_g2_m = None
            db_fi_m = None

        pinfo_r1 = 0
        if vcands:
            try:
                if use_sufmax:
                    slots, pinfo = place_mass_vnp_sufmax(
                        db_keys,
                        db_neural,
                        vcands,
                        lib_max=float(lib_max_by_mol[mi]),
                        lib_gate=lib_gate,
                        db_shortlist_keys=sl_keys_by_mol.get(mi, set()),
                        score_key="score_p2",
                        neural_key="s_neural_virt",
                        top_k=min(int(keep), MAX_GUESSES),
                        delta_r2=delta_r2,
                        delta_tail=delta_tail,
                        k_max=k_max,
                        allow_rank1=allow_rank1,
                        r1_ref=r1_ref,
                        tau1=tau1,
                        r1_lib_gate=r1_lib_gate,
                        ps1_min=ps1_min,
                        db_top_g2=db_g2_m,
                        db_top_fiora=db_fi_m,
                        matched_g2_weight=matched_g2_w,
                        matched_fiora_weight=matched_fi_w,
                        r1_gap_weight=r1_gap_w,
                        r1_npar_weight=r1_npar_w,
                    )
                    if c1_health is not None and pinfo.get("r1_gap_p2") is not None:
                        gp = float(pinfo["r1_gap_p2"])
                        if math.isfinite(gp):
                            c1_health["r1_gap_p2_finite_mols"] += 1
                            prev_mx = c1_health["r1_gap_p2_max"]
                            if prev_mx is None or gp > prev_mx:
                                c1_health["r1_gap_p2_max"] = gp
                elif allow_rank1:
                    slots, pinfo = place_mass_vnp_cal_r1(
                        db_keys,
                        db_neural,
                        vcands,
                        lib_max=float(lib_max_by_mol[mi]),
                        lib_gate=lib_gate,
                        r1_lib_gate=r1_lib_gate,
                        db_shortlist_keys=sl_keys_by_mol.get(mi, set()),
                        score_key="score_p2",
                        neural_key="s_neural_virt",
                        top_k=min(int(keep), MAX_GUESSES),
                        tau1=tau1,
                        ps1_min=ps1_min,
                        k2=k2,
                        tau2=tau2,
                        k3=k3,
                        tau3=tau3,
                    )
                else:
                    slots, pinfo = place_mass_vnp_keep1(
                        db_keys,
                        db_neural,
                        vcands,
                        lib_max=float(lib_max_by_mol[mi]),
                        lib_gate=lib_gate,
                        db_shortlist_keys=sl_keys_by_mol.get(mi, set()),
                        score_key="score_p2",
                        neural_key="s_neural_virt",
                        top_k=min(int(keep), MAX_GUESSES),
                        k2=k2,
                        tau2=tau2,
                        k3=k3,
                        tau3=tau3,
                    )
                # If keep > MAX_GUESSES (default keep=100), append remaining DB tail beyond MAX_GUESSES cleanly
                if int(keep) > MAX_GUESSES and len(db_rows) > MAX_GUESSES:
                    used_keys = {db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots}
                    for j in range(MAX_GUESSES, min(int(keep), len(db_rows))):
                        if db_keys[j] not in used_keys:
                            slots.append(("db", j))
                            used_keys.add(db_keys[j])
                    slots = slots[: int(keep)]
                if pinfo["n_inserted"] > 0:
                    mols_inserted += 1
                    total_inserted += int(pinfo["n_inserted"])
                    pinfo_r1 = int(pinfo.get("n_r1", 0))
                    ins_r1 += pinfo_r1
                    ins_r2 += int(pinfo["n_r2"])
                    ins_r3 += int(pinfo["n_r3"])
                    ins_tail += int(pinfo.get("n_tail", 0))
            except AssertionError:
                raise
            except Exception as exc:
                n_mol_errors += 1
                log(f"  mass_vnp: per-molecule fallback for {mid}: {type(exc).__name__}: {exc}")
                slots = [("db", j) for j in range(min(int(keep), len(db_rows)))]
        else:
            slots = [("db", j) for j in range(min(int(keep), len(db_rows)))]

        emitted_m: list[dict[str, Any]] = []
        for new_rk, (kind, payload) in enumerate(slots, start=1):
            if kind == "db":
                r_copy = dict(db_rows[int(payload)])
                r_copy["rank"] = int(new_rk)
                emitted_m.append(r_copy)
            else:
                vc = payload
                emitted_m.append({
                    "molecule_id": str(mid),
                    "rank": int(new_rk),
                    "key": str(vc["comp_key"]),
                    "smiles": str(vc["smiles"]),
                    "formula_key": int(vc["formula_key"]),
                    "formula_rank": 1,
                    "score": float(vc["s_neural_virt"]),
                    "prior": 0.0,
                    "formula": 0.0,
                    "spectral": float(vc["s_neural_virt"]),
                    "fragment": 0.0,
                    "analogue": 0.0,
                    "library_cosine": float("nan"),
                    "library_spectra": 0,
                    "promoted": False,
                    "source": MASS_VNP_SOURCE,
                    "simulated": float(vc["g2_hybrid"]),
                })
        assign_monotonic_inserted_scores(emitted_m)
        if str(emitted_m[0]["key"]) != pre_top1_key:
            if allow_rank1 and pinfo_r1 == 1:
                n_r1_swaps += 1
                rank1_ok = False
            else:
                rank1_ok = False
                raise AssertionError(f"mass_vnp Rank-1 lock violated for {mid}: {pre_top1_key} -> {emitted_m[0]['key']}")
        new_n_written[str(mid)] = len(emitted_m)
        out_rows.extend(emitted_m)

    if total_inserted == 0:
        if use_cuda:
            torch.cuda.empty_cache()
        r_out, m_out, t_out = _finish_noop(
            stage1_s=stage1_s, stage2_s=stage2_s, n_s1=n_tot, n_s2=n_s2, n_e1=n_e1_tot, n_e3=n_e3_tot
        )
        if c1_health is not None:
            t_out["c1_channel_health"] = c1_health
        return r_out, m_out, t_out

    out_cols: dict[str, list[Any]] = {f.name: [] for f in RANKED_SCHEMA}
    for row in out_rows:
        for name in out_cols:
            out_cols[name].append(row[name])

    new_ranked = pa.table(
        {
            "molecule_id": pa.array(out_cols["molecule_id"], pa.string()),
            "rank": pa.array(out_cols["rank"], pa.int32()),
            "key": pa.array(out_cols["key"], pa.string()),
            "smiles": pa.array(out_cols["smiles"], pa.string()),
            "formula_key": pa.array(out_cols["formula_key"], pa.uint64()),
            "formula_rank": pa.array(out_cols["formula_rank"], pa.int32()),
            "score": pa.array(out_cols["score"], pa.float64()),
            "prior": pa.array(out_cols["prior"], pa.float64()),
            "formula": pa.array(out_cols["formula"], pa.float64()),
            "spectral": pa.array(out_cols["spectral"], pa.float64(), from_pandas=True),
            "fragment": pa.array(out_cols["fragment"], pa.float64(), from_pandas=True),
            "analogue": pa.array(out_cols["analogue"], pa.float64(), from_pandas=True),
            "library_cosine": pa.array(out_cols["library_cosine"], pa.float64(), from_pandas=True),
            "library_spectra": pa.array(out_cols["library_spectra"], pa.int32()),
            "promoted": pa.array(out_cols["promoted"], pa.bool_()),
            "source": pa.array(out_cols["source"], pa.string()),
            "simulated": pa.array(out_cols["simulated"], pa.float64(), from_pandas=True),
        },
        schema=RANKED_SCHEMA,
    )
    if new_ranked.column("smiles").null_count:
        raise RuntimeError("mass_vnp emitted a candidate with null SMILES")

    mt_rows = mt.to_pylist()
    for row in mt_rows:
        nw = new_n_written.get(row["molecule_id"], 0)
        if nw > 0:
            row["status"] = "ranked"
            row["n_guesses"] = int(min(nw, MAX_GUESSES))
    new_mt = pa.Table.from_pylist(mt_rows, schema=MOLECULE_SCHEMA)

    el = round(time.time() - t0, 2)
    tot_errs = int(n_mol_errors + len(enum_error_mols))
    tel = {
        "active": True,
        "mode": mode_name,
        "v2_enabled": is_v2,
        "u2_enabled": use_u2,
        "u3_b2_enabled": use_u3_b2,
        "c1_scorer_enabled": use_c1,
        "sufmax_enabled": use_sufmax,
        "matched_g2_weight": matched_g2_w if use_sufmax else None,
        "matched_fiora_weight": matched_fi_w if use_sufmax else None,
        "r1_gap_weight": r1_gap_w if use_sufmax else None,
        "r1_npar_weight": r1_npar_w if use_sufmax else None,
        "c1_channel_health": c1_health,
        "n_rxns": n_rxns_active,
        "n_u2_rxns": n_u2_rxns_active,
        "n_tier2_parents": n_tier2_parents,
        "allow_rank1": allow_rank1,
        "r1_ref": r1_ref,
        "delta_r2": delta_r2 if use_sufmax else None,
        "delta_tail": delta_tail if use_sufmax else None,
        "k_max": k_max if use_sufmax else None,
        "k_stage2": k_stage2,
        "k2": k2,
        "tau2": tau2,
        "k3": k3,
        "tau3": tau3,
        "lib_gate": lib_gate,
        "mass_vnp_dir": assets["dir"],
        "assets_sha256": assets["sha256"],
        "has_parent_tier": bool(assets.get("has_parent_tier", False)),
        "has_cascades_2step": bool(assets.get("has_cascades_2step", False)),
        "fast_chem_tier1_native": has_tier1_native,
        "fast_chem_available": fast_chem_avail,
        "stage1_chunk_size": stage1_chunk_size,
        "stage1_chunks": n_stage1_chunks,
        "molecules_total": n_mol,
        "molecules_eligible": len(eligible_mols),
        "molecules_lib_gated": n_lib_gated,
        "molecules_inserted": mols_inserted,
        "total_inserted": total_inserted,
        "inserted_r1": ins_r1,
        "inserted_r2": ins_r2,
        "inserted_r3": ins_r3,
        "inserted_tail": ins_tail,
        "n_r1_swaps": n_r1_swaps,
        "rank1_changed_frac": round(n_r1_swaps / max(1, n_mol), 6),
        "n_mol_errors": tot_errs,
        "rank1_locked_verified": rank1_ok,
        "stage1_candidates_total": n_tot,
        "e1_candidates_total": n_e1_tot,
        "e3_candidates_total": n_e3_tot,
        "stage2_candidates_scored": n_s2,
        "reused_models": reused_models,
        "stage1_s": round(stage1_s, 2),
        "stage2_s": round(stage2_s, 2),
        "elapsed_s": el,
        "seconds": el,
    }
    log(
        f"  mass_vnp ({mode_name}): eligible={len(eligible_mols)}/{n_mol} (lib_gated={n_lib_gated}), "
        f"fast_chem_tier1_native={has_tier1_native}, s1={n_tot:,} (e1={n_e1_tot:,}, e3={n_e3_tot:,}, {tel['stage1_s']}s), "
        f"s2={n_s2:,} ({tel['stage2_s']}s), inserted={total_inserted} in {mols_inserted} mols "
        f"(r1={ins_r1}, r2={ins_r2}, r3={ins_r3}, r1_swaps={n_r1_swaps}), "
        f"errors={tot_errs}, rank1_locked={rank1_ok} ({el:.2f} s)"
    )
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()
    return new_ranked, new_mt, tel
