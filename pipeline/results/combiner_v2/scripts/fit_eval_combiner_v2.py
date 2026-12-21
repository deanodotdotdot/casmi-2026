"""Wave D (`exp-spectral-combiner-v2`) Strict Dev Folds 0-4 OOF CV + ONE Locked External CASMI Harness.

Subcommands:
  1. `check-inputs`:
     Dry-run schema & alignment audit across ALL 4 waves' dev caches (ZERO CASMI reads, ZERO fitting!).
     Verifies exact row alignment across `SETRANK_DEV_CACHE` (4 dev datasets, 396,292 rows),
     Wave C1 `ens4_AB_ema` cosines, Wave C2 `FLARE v1` + `FLARE v2` dev scores, Wave B `ICEBERG`
     (`inten_best` + `contr_last`) dev scores, Wave A `GLACIER v2` 0-miss dev stores, and optional `APRIOR`.
  2. `dev`:
     STRICT DEV FOLDS 0-4 ONLY (hard CASMI lock; excludes the 32 `fold == 'external_check'` rows from fitting!).
     - Compares `GLACIER v1` (`s3_arm3 + s2_neg`) vs `GLACIER v2` (`s3_arm3_v2 + s3_neg_v2`) vs `mixed`
       (`s3_arm3_v2 + s2_neg`) — zero sunk-cost bias!
     - Compares `FLARE v1` vs `FLARE v2` vs `FLARE v1 + FLARE v2`.
     - Compares `ICEBERG` off vs `backfill` (`inten_best`, < 2 min Kaggle) vs `ensemble` (`inten_best` / `contr_last`,
       explicitly tracking Kaggle 2x T4 runtime budget).
     - Runs 5-fold OOF CV on unseen dev folds 0-4 (NP-balanced fold weighting so GNPS cannot dominate,
       exact 0% spectral-weight shrinkage `std(new_spectral) == std(0.473_spectral)`!) comparing:
         * `0.473` baseline (`W1_t2 + FLARE v1`),
         * `linear_vp` (Candidate 1: 4-6 scalar weights + global renorm),
         * `context_vp` (Candidate 2: L2-shrunk 5-regime spectrum-only weights + per-regime/global renorm;
           selected ONLY if it cleanly beats `linear_vp` on OOF dev folds 0-4 across NP pooled, Enveda,
           and non-`[M+H]+` without hurting PubChem-only!),
         * `+ APRIOR` ablation (enabled ONLY if it improves OOF dev folds 0-4 especially non-`[M+H]+`
           with zero regression on `[M+H]+` or PubChem-only!).
     - Locks `combiner_v2.json` + SHA-256-sealed `dev_locked.json`!
  3. `external`:
     STRICTLY LOCKED! Refuses to read `casmi2022_transfer` or `casmi2017` without BOTH `--external`
     AND `--dev-locked dev_locked.json` whose SHA-256 matches `combiner_v2.json` and all locked models!
     Runs ONE locked zero-tuning check on CASMI 2022 transfer & CASMI 2017.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.aprior.model import ApriorGBDTModel  # noqa: E402
from pipeline.aprior.scorer import score_shortlist as score_aprior_shortlist  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.scorer import blend_shortlist_cosines, score_shortlist_multi  # noqa: E402
from pipeline.formula_rank.stage import sha256 as file_sha256  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    combiner,
    contrastive,
    cosine_cache,
    score,
    simulated,
    spectral_combiner_v2 as scv2,
    stage,
    weights as W,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
EXTERNAL_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+K]+",
    "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Cl]-", "[M-H2O-H]-",
)
NA_K_ADDUCTS = frozenset({"[M+Na]+", "[M+K]+"})
WATER_LOSS_ADDUCTS = frozenset({"[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"})
FORMATE_CL_ADDUCTS = frozenset({"[M+CH2O2-H]-", "[M+Cl]-"})

DEFAULT_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"

# Read-only precomputed dev caches across all 4 waves
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
T2_CROSS_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
FLARE_V1_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_EMA_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
FLARE_V2_BEST_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_best.parquet")
ICEBERG_INTEN_DEV_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
ICEBERG_CONTR_DEV_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1_contr_last/dev_unseen_iceberg_contr_last.parquet")
ICEBERG_INTEN_SRC_CKPT = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/checkpoints/iceberg_timstof_v1/contr_best.pt")
ICEBERG_CONTR_SRC_CKPT = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/checkpoints/iceberg_timstof_v1/contr_last.pt")
RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
FV2_GNPS_ENS4_CACHE = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/eval_cache/ens4_AB_ema_fe__gnps_timstof_stress.npy")
GLACIER_V2_DEV_POS_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_dev")
GLACIER_V2_DEV_NEG_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_dev")
GLACIER_V2_CASMI_POS_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_casmi")
GLACIER_V2_CASMI_NEG_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_casmi")
EXT_BASELINE_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/wave1_stack")

PRESET_COL_TO_NAME: dict[str, str] = {
    "legacy": "legacy",
    "fe": "formate_equal",
    "ma": "multi_adduct",
}
GLACIER_V2_CACHE_VERSION = "v2_routed_weighted_timstof"
ICEBERG_LOCKED_SETTINGS: dict[str, Any] = {
    "iceberg_instrument": "timsTOF",
    "iceberg_metric": "hybrid",
    "iceberg_entropy_weight": 0.5,
    "iceberg_energy_match": True,
    "iceberg_null_energy": "merge204060",
    "iceberg_max_nodes": 100,
}

# Installed production checkpoints in main checkout's read-only build/
CKPT_FLARE_V1 = INPUTS / "flare" / "flare_v1_last.pt"
CKPT_FLARE_V2_EMA = INPUTS / "flare" / "flare_v2_ema.pt"
CKPT_FLARE_V2_BEST = INPUTS / "flare" / "flare_v2_best.pt"
CKPT_GLACIER_V1_POS = INPUTS / "glacier" / "s3_arm3.pt"
CKPT_GLACIER_V1_NEG = INPUTS / "glacier" / "s2_neg.pt"
CKPT_GLACIER_V2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_GLACIER_V2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
CKPT_ICEBERG_INTEN = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"
CKPT_ICEBERG_CONTR = INPUTS / "iceberg" / "iceberg_timstof_contr_last.pt"
CKPT_RANKER_A_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt"
CKPT_RANKER_B_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"

WORK_OUT_DEFAULT = OUT / "combiner_v2"
CUT = 25
BOOT = 10000

# Exact 0.473 shipped FLARE v1 constants
FLARE_V1_LOCKED_W = 0.50
FLARE_V1_LOCKED_SCALE = 1.7380
FLARE_V1_LOCKED_RENORM = 1.1110


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_casmi_lock(datasets: list[str] | tuple[str, ...], allow_external: bool) -> None:
    """Hard CASMI lock: refuse any CASMI dataset unless `--external` + valid `dev_locked.json`."""
    if not allow_external:
        bad = [d for d in datasets if "casmi" in str(d).lower() or d in EXTERNAL_DATASETS]
        if bad:
            raise SystemExit(
                f"STRICT CASMI LOCK: refusing to read external dataset(s) {bad} without --external + verified --dev-locked"
            )


def verify_dev_locked_for_external(dev_locked_path: Path) -> dict[str, Any]:
    """Verify `dev_locked.json` exists, was locked strictly on dev folds 0-4, and matches SHA-256 of artifacts."""
    p = Path(dev_locked_path)
    if not p.is_file():
        raise SystemExit(f"STRICT CASMI LOCK: missing dev_locked.json ({p}); run `dev` evaluation first!")
    locked = json.loads(p.read_text())
    if not locked.get("strict_dev_folds_0_4_only") or locked.get("casmi_read", True):
        raise SystemExit(f"STRICT CASMI LOCK: invalid dev_locked.json ({p}): must have strict_dev_folds_0_4_only=True and casmi_read=False")
    comb_p = Path(str(locked.get("combiner_v2_path") or ""))
    if not comb_p.is_file() and comb_p.name and (p.parent / comb_p.name).is_file():
        comb_p = p.parent / comb_p.name
        locked["combiner_v2_path"] = str(comb_p)
    comb_sha = str(locked.get("combiner_v2_sha256") or "").strip()
    if not comb_p.is_file() or not comb_sha:
        raise SystemExit(f"STRICT CASMI LOCK: dev_locked.json missing valid combiner_v2_path/combiner_v2_sha256")
    scv2.load_config(comb_p, expected_sha256=comb_sha)
    ap_p_str = locked.get("aprior_model_path")
    if ap_p_str:
        ap_sha = str(locked.get("aprior_model_sha256") or "").strip()
        if not ap_sha:
            raise SystemExit("STRICT CASMI LOCK: dev_locked.json names aprior_model_path without aprior_model_sha256")
        ApriorGBDTModel.load(Path(ap_p_str), expected_sha256=ap_sha)
    for k_ckpt, k_sha in (
        ("flare_v1_checkpoint", "flare_v1_sha256"),
        ("flare_v2_checkpoint", "flare_v2_sha256"),
        ("glacier_pos_checkpoint", "glacier_pos_sha256"),
        ("glacier_neg_checkpoint", "glacier_neg_sha256"),
        ("iceberg_checkpoint", "iceberg_sha256"),
    ):
        cp_s = locked.get(k_ckpt)
        if cp_s:
            cp = Path(str(cp_s))
            exp = str(locked.get(k_sha) or "").strip()
            if not cp.is_file() or not exp:
                raise SystemExit(f"STRICT CASMI LOCK: invalid locked checkpoint entry {k_ckpt}={cp_s!r}")
            got = file_sha256(cp)
            if got != exp:
                raise RuntimeError(f"STRICT CASMI LOCK: SHA-256 mismatch for {k_ckpt}: {got} != {exp}")
    if locked.get("iceberg_checkpoint"):
        missing_ice = [k for k in ICEBERG_LOCKED_SETTINGS if k not in locked]
        if missing_ice:
            raise SystemExit(f"STRICT CASMI LOCK: dev_locked.json missing locked ICEBERG settings {missing_ice}")
    return locked


def verify_iceberg_checkpoint_parity(src_ckpt: Path, installed_ckpt: Path) -> dict[str, Any]:
    """Fail-fast parity verifier between an ICEBERG dev-score source checkpoint and the installed checkpoint.

    Passes ONLY if EITHER exact file SHA-256 matches OR `gen_config`, `inten_config`, `gen_state_dict`,
    and `inten_state_dict` are bit-identical (`weight_parity_max_abs_diff == 0.0`).
    """
    src_p = Path(src_ckpt)
    inst_p = Path(installed_ckpt)
    if not src_p.is_file():
        raise FileNotFoundError(f"Missing ICEBERG source checkpoint: {src_p}")
    if not inst_p.is_file():
        raise FileNotFoundError(f"Missing installed ICEBERG checkpoint: {inst_p}")
    src_sha = file_sha256(src_p)
    inst_sha = file_sha256(inst_p)
    if src_sha == inst_sha:
        return {
            "exact_file_sha256_match": True,
            "configs_equal": True,
            "weight_parity_max_abs_diff": 0.0,
            "src_checkpoint": str(src_p.resolve()),
            "src_sha256": src_sha,
            "installed_checkpoint": str(inst_p.resolve()),
            "installed_sha256": inst_sha,
        }
    import torch

    a = torch.load(src_p, map_location="cpu", weights_only=True)
    b = torch.load(inst_p, map_location="cpu", weights_only=True)
    for cfg_k in ("gen_config", "inten_config"):
        if a.get(cfg_k) != b.get(cfg_k):
            raise RuntimeError(f"ICEBERG checkpoint {cfg_k} mismatch between {src_p} and {inst_p}")
    max_diff = 0.0
    n_tensors = 0
    for sd_k in ("gen_state_dict", "inten_state_dict"):
        da, db = a.get(sd_k), b.get(sd_k)
        if not isinstance(da, dict) or not isinstance(db, dict) or set(da.keys()) != set(db.keys()):
            raise RuntimeError(f"ICEBERG checkpoint {sd_k} key mismatch between {src_p} and {inst_p}")
        for tk in sorted(da.keys()):
            ta, tb = da[tk], db[tk]
            if ta.shape != tb.shape or ta.dtype != tb.dtype:
                raise RuntimeError(
                    f"ICEBERG checkpoint {sd_k}[{tk!r}] shape/dtype mismatch: "
                    f"{tuple(ta.shape)}/{ta.dtype} vs {tuple(tb.shape)}/{tb.dtype}"
                )
            if ta.numel() > 0:
                d = float(torch.max(torch.abs(ta.to(torch.float64) - tb.to(torch.float64))).item())
                if not np.isfinite(d) or d > max_diff:
                    max_diff = d
            n_tensors += 1
    if max_diff != 0.0:
        raise RuntimeError(
            f"ICEBERG checkpoint weight mismatch between {src_p} ({src_sha[:12]}) and {inst_p} ({inst_sha[:12]}): "
            f"max_abs_diff={max_diff}"
        )
    return {
        "exact_file_sha256_match": False,
        "configs_equal": True,
        "weight_parity_max_abs_diff": 0.0,
        "n_tensors_checked": int(n_tensors),
        "src_checkpoint": str(src_p.resolve()),
        "src_sha256": src_sha,
        "installed_checkpoint": str(inst_p.resolve()),
        "installed_sha256": inst_sha,
    }


def compute_mean_anchor_spectral(
    ranker_vals: np.ndarray,
    glacier_vals: np.ndarray | None,
    frag_loss_ana_vals: np.ndarray | None,
    *,
    b_w: float,
    c_w: float,
) -> np.ndarray:
    """Exact shortlist spectral mean anchor matching `stage.py`'s `base_spectral_short` bit-for-bit:
    `b_w * ranker + c_w * nan_to_0(glacier) + (frag_loss_ana if included else 0)`."""
    r = np.nan_to_num(np.asarray(ranker_vals, dtype=np.float64), nan=0.0)
    f = np.zeros_like(r) if frag_loss_ana_vals is None else np.nan_to_num(np.asarray(frag_loss_ana_vals, dtype=np.float64), nan=0.0)
    if glacier_vals is None:
        return float(b_w) * r + f
    g = np.asarray(glacier_vals, dtype=np.float64)
    return float(b_w) * r + np.where(np.isfinite(g), float(c_w) * g, 0.0) + f


def select_aprior_weight(
    base_cfg: dict[str, Any],
    base_ev: Any,
    weight_grid: tuple[float, ...],
    eval_fn,
    compare_fn,
) -> tuple[dict[str, Any], Any, float, dict[str, Any]]:
    """Evaluate every candidate `w_ap` cleanly against the FROZEN `w = 0.0` baseline (never mutating baseline!)."""
    best_cfg = base_cfg
    best_ev = base_ev
    best_ap_w = 0.0
    best_ap_gain = 0.0
    ablation: dict[str, Any] = {}
    for w_ap in weight_grid:
        ap_ev, ap_cfg, ap_st = eval_fn(float(w_ap))
        comp = compare_fn(base_ev, ap_ev)
        ablation[f"w_{float(w_ap):.2f}"] = {"vs_winner": comp, "stats": ap_st}
        if (
            comp["np_folds_0_4_only"]["diff"] > best_ap_gain
            and comp["adduct_non_mh"]["diff"] > 0.0
            and comp["adduct_[M+H]+"]["diff"] >= -0.0005
            and comp["dev_pubchem_only"]["diff"] >= -0.0005
        ):
            best_ap_gain = float(comp["np_folds_0_4_only"]["diff"])
            best_ap_w = float(w_ap)
            best_cfg = ap_cfg
            best_ev = ap_ev
    return best_cfg, best_ev, best_ap_w, ablation


def _compute_external_glacier_scores(
    glacier_col: str,
    g_v1: np.ndarray,
    spec_path: Path,
    mols: list[str],
    mol_arr: np.ndarray,
    in_sl: np.ndarray,
    smis: np.ndarray,
    neg_master: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    pos_sha: str | None,
    neg_sha: str | None,
    *,
    pos_store: Path = GLACIER_V2_CASMI_POS_STORE,
    neg_store: Path = GLACIER_V2_CASMI_NEG_STORE,
    processes: int = 12,
) -> np.ndarray:
    """Dispatch external CASMI GLACIER scoring strictly matching the dev-locked `glacier_col`."""
    if glacier_col == "glacier_v1_hybrid":
        return np.asarray(g_v1, dtype=np.float64)
    if glacier_col not in ("glacier_v2_hybrid", "glacier_mixed_hybrid"):
        raise ValueError(f"unsupported locked glacier_col {glacier_col!r}")

    from pipeline.glacier._chem import normalize_smiles
    from pipeline.glacier.timstof import simulable_smiles
    from pipeline.results.flare.scripts import eval_flare_external as EFE

    q_routed, _ = simulated.query_spectra_routed(
        spec_path,
        mols,
        null_policy="merge204060",
        merge_mode="bpi",
        energy_match=True,
        neg_mode="adduct_energy",
        neg_instrument="timsTOF",
        pos_mode="mh",
    )
    has_sp = np.zeros(len(mols), dtype=bool)
    has_sp[list(q_routed)] = True
    sel = np.flatnonzero(np.asarray(in_sl, dtype=bool) & has_sp[mol_arr])
    g_out = np.full(len(mol_arr), np.nan, dtype=np.float64)
    if len(sel) == 0:
        return g_out

    sm_sel = np.asarray(smis, dtype=object)[sel]
    pos_need_e: dict[float, set[str]] = {}
    neg_need_k: dict[tuple[str, float, str], set[str]] = {}
    neg_smis: set[str] = set()
    for m_c, s_v in zip(mol_arr[sel].tolist(), sm_sel.tolist()):
        s_str = str(s_v)
        for ent in q_routed.get(m_c, ()):
            fam, plan = ent[4], ent[5]
            if fam == "N":
                neg_smis.add(s_str)
                for ev, _ in plan:
                    neg_need_k.setdefault((ent[6], float(ev), ent[7]), set()).add(s_str)
            else:
                for ev, _ in plan:
                    pos_need_e.setdefault(float(ev), set()).add(s_str)

    empty_sim = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    pos_sims_by_e: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for ev, need in sorted(pos_need_e.items()):
        got = simulated.store_lookup(
            [pos_store], need, glacier_sha256=pos_sha, log=lambda *a: None,
            adduct="[M+H]+", energy=ev, instrument="timsTOF",
        )
        miss = need - set(got)
        sim_miss = [s for s in miss if simulable_smiles(s, adduct="[M+H]+") is not None]
        if sim_miss:
            raise AssertionError(
                f"GLACIER v2 external pos store ({pos_store}) missing {len(sim_miss)} simulable SMILES at {ev} eV"
            )
        for s in miss:
            got[s] = empty_sim
        pos_sims_by_e[ev] = got

    if glacier_col == "glacier_v2_hybrid":
        neg_sims_by_k: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for k, need in sorted(neg_need_k.items()):
            got = simulated.store_lookup(
                [neg_store], need, glacier_sha256=neg_sha, log=lambda *a: None,
                adduct=k[0], energy=k[1], instrument=k[2],
            )
            miss = need - set(got)
            sim_miss = [s for s in miss if simulable_smiles(s, adduct=k[0]) is not None]
            if sim_miss:
                raise AssertionError(
                    f"GLACIER v2 external neg store ({neg_store}) missing {len(sim_miss)} simulable SMILES for {k}"
                )
            for s in miss:
                got[s] = empty_sim
            neg_sims_by_k[k] = got
    else:
        gs_map = {s: normalize_smiles(s) for s in neg_smis}
        neg_sims_by_k, _ = EFE._build_neg_sims_by_key(neg_need_k, neg_master, gs_map)

    g_out[sel] = simulated.routed_cosines(
        mol_arr[sel], sm_sel, q_routed, pos_sims_by_e, {},
        neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=processes,
    )
    return g_out


# ---------------------------------------------------------------------------------------------------
# Subcommand 1: `check-inputs` (Phase 1 dry-run schema & alignment audit — ZERO CASMI, ZERO fitting!)
# ---------------------------------------------------------------------------------------------------

def check_inputs(
    *,
    aprior_data: Path | None = None,
    aprior_model: Path | None = None,
) -> dict[str, Any]:
    """Verify exact existence, schemas, row counts, `(dataset, molecule_id, key, orig_row)` alignment,
    ICEBERG checkpoint weight parity, and live 0-miss GLACIER v2 dev lookup + `routed_cosines` execution
    across ALL 4 waves' precomputed dev caches (strictly dev folds 0-4, ZERO CASMI!)."""
    assert_casmi_lock(DEV_DATASETS, allow_external=False)
    t0 = time.monotonic()

    meta_p = SETRANK_DEV_CACHE / "meta.parquet"
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing dev meta.parquet: {meta_p}")
    meta = pq.read_table(meta_p).to_pandas()
    assert_casmi_lock(meta["dataset"].unique().tolist(), allow_external=False)

    dev_rows_by_ds: dict[str, int] = {}
    key_index_frames: list[pd.DataFrame] = []
    dev_sl_by_ds: dict[str, pd.DataFrame] = {}
    for ds in DEV_DATASETS:
        p = SETRANK_DEV_CACHE / f"{ds}.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Missing dev pack: {p}")
        df = pq.read_table(p, columns=["molecule_id", "key", "orig_row", "in_shortlist", "has_glacier", "frag", "raw_frag_water", "raw_loss", "ana", "raw_ana"]).to_pandas()
        dev_rows_by_ds[ds] = int(len(df))
        # Verify SETRANK_DEV_CACHE `frag` == f * raw_frag_water + l * raw_loss and `ana` == an * raw_ana
        w_ship = combiner.resolve(DEFAULT_SET)
        f_err = float(np.max(np.abs(df["frag"].to_numpy(float) - (w_ship["f"] * df["raw_frag_water"].to_numpy(float) + w_ship["l"] * df["raw_loss"].to_numpy(float)))))
        a_err = float(np.max(np.abs(df["ana"].to_numpy(float) - (w_ship["an"] * df["raw_ana"].to_numpy(float)))))
        if f_err > 1e-6 or a_err > 1e-6:
            raise AssertionError(f"{ds}: frag/ana formula mismatch vs shipped weights (f_err={f_err}, a_err={a_err})")
        part = df[["molecule_id", "key", "orig_row"]].copy()
        part.insert(0, "dataset", ds)
        key_index_frames.append(part)
        dev_sl_by_ds[ds] = df[["molecule_id", "orig_row", "in_shortlist"]]

    ref_idx = pd.concat(key_index_frames, ignore_index=True)
    n_total_rows = int(len(ref_idx))

    def _verify_aligned_parquet(name: str, path: Path, required_cols: list[str]) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}: {path}")
        schema_cols = pq.read_schema(path).names
        missing_c = [c for c in required_cols if c not in schema_cols]
        if missing_c:
            raise ValueError(f"{name} ({path}) missing required columns {missing_c}; has {schema_cols}")
        t = pq.read_table(path, columns=["dataset", "molecule_id", "key", "orig_row", *required_cols]).to_pandas()
        if len(t) != n_total_rows:
            raise AssertionError(f"{name}: row count {len(t)} != {n_total_rows}")
        # Verify exact dataset-wise orig_row + key alignment
        aligned = True
        for ds in DEV_DATASETS:
            a = ref_idx[ref_idx["dataset"] == ds].reset_index(drop=True)
            b = t[t["dataset"] == ds].reset_index(drop=True)
            if len(a) != len(b):
                aligned = False
                break
            if not ((a["orig_row"].to_numpy() == b["orig_row"].to_numpy()).all() and (a["key"].to_numpy() == b["key"].to_numpy()).all()):
                aligned = False
                break
        if not aligned:
            raise AssertionError(f"{name} ({path}) is NOT row-aligned with SETRANK_DEV_CACHE!")
        fin_counts = {c: int(np.isfinite(t[c].to_numpy(np.float64)).sum()) for c in required_cols if np.issubdtype(t[c].dtype, np.number)}
        return {
            "path": str(path),
            "rows": int(len(t)),
            "aligned_exact": True,
            "columns": schema_cols,
            "finite_counts": fin_counts,
        }

    caches = {
        "flare_v1": _verify_aligned_parquet("FLARE v1 dev scores", FLARE_V1_DEV_SCORES, ["flare_score", "flare_maxsim"]),
        "flare_v2_ema": _verify_aligned_parquet("FLARE v2 ema dev scores", FLARE_V2_EMA_DEV_SCORES, ["flare_score", "flare_score_legacy", "flare_score_fe", "flare_score_ma"]),
        "flare_v2_best": _verify_aligned_parquet("FLARE v2 best dev scores", FLARE_V2_BEST_DEV_SCORES, ["flare_score", "flare_score_legacy", "flare_score_fe", "flare_score_ma"]),
        "iceberg_inten_best": _verify_aligned_parquet("ICEBERG inten_best dev scores", ICEBERG_INTEN_DEV_SCORES, ["iceberg_hybrid", "iceberg_cosine", "iceberg_entropy"]),
        "iceberg_contr_last": _verify_aligned_parquet("ICEBERG contr_last dev scores", ICEBERG_CONTR_DEV_SCORES, ["iceberg_hybrid", "iceberg_cosine", "iceberg_entropy"]),
    }

    # Verify Wave B ICEBERG dev-score source checkpoints match installed checkpoints bit-for-bit!
    iceberg_parity = {
        "inten_best": verify_iceberg_checkpoint_parity(ICEBERG_INTEN_SRC_CKPT, CKPT_ICEBERG_INTEN),
        "contr_last": verify_iceberg_checkpoint_parity(ICEBERG_CONTR_SRC_CKPT, CKPT_ICEBERG_CONTR),
    }

    # Verify Wave C1 ens4_AB_ema cosines & GNPS compact cache
    rv22_status: dict[str, Any] = {}
    for ds in NP_DATASETS:
        ca = RV22_COSINES / "v2v2_A_best_ema" / ds / "record.json"
        cb = RV22_COSINES / "v2v2_B_best_ema" / ds / "record.json"
        rv22_status[ds] = {"A_best_ema_cache": ca.is_file(), "B_best_ema_cache": cb.is_file()}
        if not (ca.is_file() and cb.is_file()):
            raise FileNotFoundError(f"Missing Wave C1 cosine cache for {ds}: {ca} / {cb}")
    if FV2_GNPS_ENS4_CACHE.is_file():
        arr = np.load(FV2_GNPS_ENS4_CACHE)
        if len(arr) != dev_rows_by_ds["gnps_timstof_stress"]:
            raise AssertionError(f"GNPS ens4 cache len {len(arr)} != {dev_rows_by_ds['gnps_timstof_stress']}")
        rv22_status["gnps_timstof_stress"] = {"precomputed_npy": str(FV2_GNPS_ENS4_CACHE), "rows": int(len(arr))}
    else:
        rv22_status["gnps_timstof_stress"] = {"precomputed_npy": None, "note": "will compute on-the-fly from installed checkpoints"}

    # Verify Wave A GLACIER v2 dev stores + live 0-miss lookups + routed_cosines smoke test!
    g2_stores: dict[str, Any] = {}
    for name, sdir in (("pos_dev", GLACIER_V2_DEV_POS_STORE), ("neg_dev", GLACIER_V2_DEV_NEG_STORE)):
        parts = sorted(sdir.glob("*.parquet")) if sdir.is_dir() else []
        if not parts:
            raise FileNotFoundError(f"Missing GLACIER v2 dev store shards in {sdir}")
        n_sim_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
        g2_stores[name] = {
            "path": str(sdir),
            "shards": len(parts),
            "total_sim_rows": int(n_sim_rows),
            "schema": pq.read_schema(parts[0]).names,
        }

    pos_sha = file_sha256(CKPT_GLACIER_V2_POS)
    neg_sha = file_sha256(CKPT_GLACIER_V2_NEG)
    g2_live_verify: dict[str, Any] = {}
    for ds in DEV_DATASETS:
        df_sl = dev_sl_by_ds[ds]
        pk = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["orig_row", "smiles"]).to_pandas()
        assert (pk["orig_row"].to_numpy() == df_sl["orig_row"].to_numpy()).all()
        smis_arr = pk["smiles"].astype(str).to_numpy()
        mols = sorted(df_sl["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df_sl["molecule_id"].map(mp).to_numpy(np.int64)
        sl_idx = np.flatnonzero(df_sl["in_shortlist"].to_numpy(bool))
        sl_mol = mol_arr[sl_idx]
        sl_smis = smis_arr[sl_idx]

        spec_path = Path(json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]["spectra"])
        null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
        em = False if ds == "gnps_timstof_stress" else True
        q_routed, _ = simulated.query_spectra_routed(
            spec_path, mols, null_policy=null_pol, merge_mode="bpi",
            energy_match=em, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh",
        )
        pos_need_e: dict[float, set[str]] = {}
        neg_need_k: dict[tuple[str, float, str], set[str]] = {}
        for m_c, s_v in zip(sl_mol.tolist(), sl_smis.tolist()):
            for ent in q_routed.get(m_c, ()):
                fam, plan = ent[4], ent[5]
                if fam == "N":
                    for ev, _ in plan:
                        neg_need_k.setdefault((ent[6], float(ev), ent[7]), set()).add(s_v)
                else:
                    for ev, _ in plan:
                        pos_need_e.setdefault(float(ev), set()).add(s_v)

        pos_sims_by_e: dict[float, dict] = {}
        pos_tot = 0
        for ev, need in sorted(pos_need_e.items()):
            got = simulated.store_lookup(
                [GLACIER_V2_DEV_POS_STORE], need, glacier_sha256=pos_sha, log=lambda *a: None,
                adduct="[M+H]+", energy=ev, instrument="timsTOF",
            )
            missing = need - set(got)
            assert not missing, f"GLACIER v2 dev pos store missing {len(missing)} SMILES for {ds} at {ev} eV"
            pos_sims_by_e[ev] = got
            pos_tot += len(need)

        neg_sims_by_k: dict[tuple[str, float, str], dict] = {}
        neg_tot = 0
        for k, need in sorted(neg_need_k.items()):
            got = simulated.store_lookup(
                [GLACIER_V2_DEV_NEG_STORE], need, glacier_sha256=neg_sha, log=lambda *a: None,
                adduct=k[0], energy=k[1], instrument=k[2],
            )
            missing = need - set(got)
            assert not missing, f"GLACIER v2 dev neg store missing {len(missing)} SMILES for {ds} at {k}"
            neg_sims_by_k[k] = got
            neg_tot += len(need)

        ds_info: dict[str, Any] = {"pos_lookups": int(pos_tot), "pos_misses": 0, "neg_lookups": int(neg_tot), "neg_misses": 0}
        if ds == "enveda_natural_products":
            # Live routed_cosines smoke check + spectrum-count-weighted identity proof on dual-mode molecules
            dual_mols = [m_c for m_c, es in q_routed.items() if any(e[4] == "H" for e in es) and any(e[4] == "N" for e in es)]
            sample_mols = set(dual_mols[:5]) if dual_mols else set(list(q_routed)[:5])
            samp_mask = np.array([m_c in sample_mols for m_c in sl_mol.tolist()], dtype=bool)
            samp_idx = sl_idx[samp_mask][:100]
            q_pos_only = {m_c: [e for e in es if e[4] != "N"] for m_c, es in q_routed.items() if any(e[4] != "N" for e in es)}
            q_neg_only = {m_c: [e for e in es if e[4] == "N"] for m_c, es in q_routed.items() if any(e[4] == "N" for e in es)}
            g_all_s = simulated.routed_cosines(
                mol_arr[samp_idx], smis_arr[samp_idx], q_routed, pos_sims_by_e, {},
                neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=1,
            )
            g_pos_s = simulated.routed_cosines(
                mol_arr[samp_idx], smis_arr[samp_idx], q_pos_only, pos_sims_by_e, {},
                metric="hybrid", entropy_weight=0.5, processes=1,
            )
            g_neg_s = simulated.routed_cosines(
                mol_arr[samp_idx], smis_arr[samp_idx], q_neg_only, {}, {},
                neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=1,
            )
            n_p = np.array([sum(1 for e in q_routed[m_c] if e[4] != "N") for m_c in mol_arr[samp_idx].tolist()], dtype=np.float64)
            n_n = np.array([sum(1 for e in q_routed[m_c] if e[4] == "N") for m_c in mol_arr[samp_idx].tolist()], dtype=np.float64)
            wt_comb = (n_p * g_pos_s + n_n * g_neg_s) / (n_p + n_n)
            max_wt_err = float(np.max(np.abs(g_all_s - wt_comb)))
            assert np.isfinite(g_all_s).all() and max_wt_err < 1e-12, f"routed_cosines weighted parity failed: {max_wt_err}"
            ds_info["routed_cosines_smoke_rows"] = int(len(samp_idx))
            ds_info["routed_cosines_weighted_parity_max_err"] = max_wt_err
        g2_live_verify[ds] = ds_info

    # Verify dev spectra + 5-regime distribution
    if not DEV_SPECTRA.is_file():
        raise FileNotFoundError(f"Missing dev spectra parquet: {DEV_SPECTRA}")
    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    reg_counts = Counter(scv2.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist())

    # Verify all installed production checkpoints exist in main checkout's build/
    ckpts = {
        "flare_v1": CKPT_FLARE_V1,
        "flare_v2_ema": CKPT_FLARE_V2_EMA,
        "flare_v2_best": CKPT_FLARE_V2_BEST,
        "glacier_v1_pos": CKPT_GLACIER_V1_POS,
        "glacier_v1_neg": CKPT_GLACIER_V1_NEG,
        "glacier_v2_pos": CKPT_GLACIER_V2_POS,
        "glacier_v2_neg": CKPT_GLACIER_V2_NEG,
        "iceberg_inten_best": CKPT_ICEBERG_INTEN,
        "iceberg_contr_last": CKPT_ICEBERG_CONTR,
        "ranker_v2_v2_A_ema": CKPT_RANKER_A_EMA,
        "ranker_v2_v2_B_ema": CKPT_RANKER_B_EMA,
    }
    ckpt_status = {k: {"path": str(p), "exists": p.is_file(), "mb": round(p.stat().st_size / 1e6, 1) if p.is_file() else 0.0} for k, p in ckpts.items()}
    missing_ckpts = [k for k, v in ckpt_status.items() if not v["exists"]]
    if missing_ckpts:
        raise FileNotFoundError(f"Missing installed checkpoint(s): {missing_ckpts}")

    # Verify shipped ens4 weight set loads cleanly via combiner.configure
    ens4_cfg = combiner.configure(ENS4_SET, ["m0"], score.Q, log=lambda *a: None)
    assert ens4_cfg.ranker["adduct_weights"] == "formate_equal"
    assert len(ens4_cfg.ranker["ranker_files"]) == 4

    report = {
        "status": "PASS",
        "casmi_read": False,
        "seconds": round(time.monotonic() - t0, 2),
        "dev_molecules": int(len(meta)),
        "dev_folds_0_4_molecules": int((meta["fold"].astype(str) != "external_check").sum()),
        "dev_rows_total": n_total_rows,
        "dev_rows_by_dataset": dev_rows_by_ds,
        "frag_ana_weight_parity": "exact (< 1e-6)",
        "regime_counts_dev": dict(reg_counts),
        "caches": caches,
        "iceberg_checkpoint_parity": iceberg_parity,
        "wave_c1_ens4": rv22_status,
        "wave_a_glacier_v2_dev_stores": g2_stores,
        "wave_a_glacier_v2_live_verify": g2_live_verify,
        "installed_checkpoints": ckpt_status,
        "shipped_ens4_weight_set": {"name": ENS4_SET, "ranker_files": ens4_cfg.ranker["ranker_files"], "adduct_weights": ens4_cfg.ranker["adduct_weights"]},
        "aprior_data_exists": bool(aprior_data and Path(aprior_data).is_file()),
        "aprior_model_exists": bool(aprior_model and Path(aprior_model).is_file()),
    }
    return report


# ---------------------------------------------------------------------------------------------------
# Shared evaluation helpers (dev folds 0-4 + locked external)
# ---------------------------------------------------------------------------------------------------

def paired_stats(a: np.ndarray, b: np.ndarray, pa_: np.ndarray, pb_: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((pa_ == 1).sum()),
        "top1_variant": int((pb_ == 1).sum()),
    }


def eval_scores_on_pack(
    df: pd.DataFrame,
    scores_all: np.ndarray,
    pop_mids: list[str],
    lib_col: str | None = None,
    cutoff: float = score.CUTOFF,
) -> tuple[pd.Series, pd.Series]:
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    fr = df["formula_rank"].to_numpy(np.int64)
    is_ans = df["is_answer"].to_numpy(bool)
    lib_v = None if lib_col is None else df[lib_col].to_numpy(np.float64)
    perm, _ = score.order(mol_arr, np.nan_to_num(scores_all, nan=-1e9), fr, lib_v, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(perm)]
    place = {}
    for mi, mid in enumerate(mols):
        a, b = int(starts[mi]), int(ends[mi])
        p = np.nan
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                p = float(k_idx + 1)
                break
        place[mid] = p
    idx = pd.Index(pop_mids, name="molecule_id")
    p_ser = pd.Series(place).reindex(idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def _attach_adduct_and_regime(meta: pd.DataFrame, spectra_parquet: Path) -> pd.DataFrame:
    meta = meta.copy()
    sp = pq.read_table(spectra_parquet, columns=["molecule_id", "adduct"]).to_pandas()
    sp["na"] = sp["adduct"].map(norm_adduct)
    ads_by_mol = sp.groupby("molecule_id")["na"].agg(set).to_dict()
    mids = meta["molecule_id"].tolist()
    meta["regime"] = [scv2.classify_regime(ads_by_mol.get(m, ())) for m in mids]
    for ad in TARGET_10_ADDUCTS:
        meta[f"has_ad_{ad}"] = [ad in ads_by_mol.get(m, ()) for m in mids]
    meta["has_non_mh"] = [any(a != "[M+H]+" for a in ads_by_mol.get(m, ())) for m in mids]
    meta["has_na_k"] = [bool(ads_by_mol.get(m, set()) & NA_K_ADDUCTS) for m in mids]
    meta["has_water_loss"] = [bool(ads_by_mol.get(m, set()) & WATER_LOSS_ADDUCTS) for m in mids]
    meta["has_formate_cl"] = [bool(ads_by_mol.get(m, set()) & FORMATE_CL_ADDUCTS) for m in mids]
    return meta


def summarize_dev_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_dev04 = meta["fold"].astype(str) != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices: list[tuple[str, pd.Series]] = [
        ("enveda_natural_products", meta["dataset"] == "enveda_natural_products"),
        ("timsbench_plant_standards", meta["dataset"] == "timsbench_plant_standards"),
        ("public_natural_products", meta["dataset"] == "public_natural_products"),
        ("gnps_timstof_stress", meta["dataset"] == "gnps_timstof_stress"),
        ("np_pooled", is_np),
        ("np_folds_0_4_only", is_np & is_dev04),
        ("dev_pooled", pd.Series(True, index=meta.index)),
        ("dev_folds_0_4_only", is_dev04),
        ("dev_annotated", ~is_pub),
        ("dev_pubchem_only", is_pub),
        ("np_annotated", is_np & (~is_pub)),
        ("np_pubchem_only", is_np & is_pub),
        ("dev_pos_only", meta["polarity"] == "pos_only"),
        ("dev_both", meta["polarity"] == "both"),
        ("dev_neg_only", meta["polarity"] == "neg_only"),
        ("adduct_non_mh", meta["has_non_mh"]),
        ("adduct_na_k", meta["has_na_k"]),
        ("adduct_water_loss", meta["has_water_loss"]),
        ("adduct_formate_cl", meta["has_formate_cl"]),
    ]
    for r in scv2.REGIMES:
        slices.append((f"regime_{r}", meta["regime"] == r))
    for ad in TARGET_10_ADDUCTS:
        slices.append((f"adduct_{ad}", meta[f"has_ad_{ad}"]))
    for name, mask in slices:
        mids = meta.loc[mask, "molecule_id"].tolist()
        if not mids:
            continue
        out[name] = paired_stats(
            rr_base.reindex(mids).to_numpy(float),
            rr_var.reindex(mids).to_numpy(float),
            p_base.reindex(mids).to_numpy(float),
            p_var.reindex(mids).to_numpy(float),
            rng,
        )
    return out


def _compute_or_load_glacier_v2_dev_scores(
    dfs: dict[str, pd.DataFrame],
    cache_path: Path,
    *,
    processes: int = 12,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute/load GLACIER v2 pos (`s3_arm3_v2`) & neg (`s3_neg_v2`) hybrid similarities on the 4 dev packs
    directly from the 0-miss dev stores (ZERO GPU, pure CPU similarity scoring, cached in our worktree build/)."""
    if cache_path.is_file():
        meta_md = pq.read_schema(cache_path).metadata or {}
        if meta_md.get(b"glacier_v2_cache_version", b"").decode() == GLACIER_V2_CACHE_VERSION:
            tbl = pq.read_table(cache_path).to_pandas()
            out: dict[str, dict[str, np.ndarray]] = {}
            ok = True
            for ds in DEV_DATASETS:
                sub = tbl[tbl["dataset"] == ds].reset_index(drop=True)
                if len(sub) != len(dfs[ds]) or not (sub["orig_row"].to_numpy() == dfs[ds]["orig_row"].to_numpy()).all():
                    ok = False
                    break
                out[ds] = {
                    "glacier_v2_pos": sub["glacier_v2_pos"].to_numpy(np.float64),
                    "glacier_v2_neg": sub["glacier_v2_neg"].to_numpy(np.float64),
                    "glacier_v2_hybrid": sub["glacier_v2_hybrid"].to_numpy(np.float64),
                    "glacier_mixed_hybrid": sub["glacier_mixed_hybrid"].to_numpy(np.float64),
                }
            if ok:
                log(f"Loaded cached GLACIER v2 dev similarities from {cache_path}")
                return out

    log("Computing GLACIER v2 dev hybrid similarities from 0-miss dev stores (cached for reuse)...")
    pos_sha = file_sha256(CKPT_GLACIER_V2_POS)
    neg_sha = file_sha256(CKPT_GLACIER_V2_NEG)
    out = {}
    frames: list[pd.DataFrame] = []

    for ds in DEV_DATASETS:
        df = dfs[ds]
        pk = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["orig_row", "smiles"]).to_pandas()
        assert (pk["orig_row"].to_numpy() == df["orig_row"].to_numpy()).all()
        smis = pk["smiles"].astype(str).to_numpy()
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        in_sl = df["in_shortlist"].to_numpy(bool)
        sl_idx = np.flatnonzero(in_sl)
        sl_mol = mol_arr[sl_idx]
        sl_smis = smis[sl_idx]

        cap = json.loads((CAPTURES / ds / "capture.json").read_text())
        spec_path = Path(cap["inputs"]["spectra"])
        # s3_arm3_v2_from_s3v1_dev holds timsTOF shards (0 misses across all 4 dev datasets);
        # gnps_timstof_stress was simulated at 35 eV only (gnps_35ev_only=True).
        inst = "timsTOF"
        null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
        em = False if ds == "gnps_timstof_stress" else True
        q_routed, _ = simulated.query_spectra_routed(
            spec_path,
            mols,
            null_policy=null_pol,
            merge_mode="bpi",
            energy_match=em,
            neg_mode="adduct_energy",
            neg_instrument="timsTOF",
            pos_mode="mh",
        )
        pos_need_e: dict[float, set[str]] = {}
        neg_need_k: dict[tuple[str, float, str], set[str]] = {}
        for m_c, s_v in zip(sl_mol.tolist(), sl_smis.tolist()):
            for ent in q_routed.get(m_c, ()):
                fam, plan = ent[4], ent[5]
                if fam == "N":
                    for ev, _ in plan:
                        neg_need_k.setdefault((ent[6], float(ev), ent[7]), set()).add(s_v)
                else:
                    for ev, _ in plan:
                        pos_need_e.setdefault(float(ev), set()).add(s_v)

        pos_sims_by_e: dict[float, dict] = {}
        for ev, need in sorted(pos_need_e.items()):
            got = simulated.store_lookup(
                [GLACIER_V2_DEV_POS_STORE], need, glacier_sha256=pos_sha, log=lambda *a: None,
                adduct="[M+H]+", energy=ev, instrument=inst,
            )
            missing = need - set(got)
            assert not missing, f"GLACIER v2 dev pos store missing {len(missing)} SMILES for {ds} at {ev} eV"
            pos_sims_by_e[ev] = got

        neg_sims_by_k: dict[tuple[str, float, str], dict] = {}
        for k, need in sorted(neg_need_k.items()):
            got = simulated.store_lookup(
                [GLACIER_V2_DEV_NEG_STORE], need, glacier_sha256=neg_sha, log=lambda *a: None,
                adduct=k[0], energy=k[1], instrument=k[2],
            )
            missing = need - set(got)
            assert not missing, f"GLACIER v2 dev neg store missing {len(missing)} SMILES for {ds} at {k}"
            neg_sims_by_k[k] = got

        # Score pos-only, neg-only, and combined hybrid via simulated.routed_cosines
        q_pos_only = {m_c: [e for e in es if e[4] != "N"] for m_c, es in q_routed.items() if any(e[4] != "N" for e in es)}
        q_neg_only = {m_c: [e for e in es if e[4] == "N"] for m_c, es in q_routed.items() if any(e[4] == "N" for e in es)}

        g2_all = np.full(len(df), np.nan, dtype=np.float64)
        g2_pos = np.full(len(df), np.nan, dtype=np.float64)
        g2_neg = np.full(len(df), np.nan, dtype=np.float64)

        has_any = np.array([m_c in q_routed for m_c in sl_mol.tolist()], dtype=bool)
        if has_any.any():
            sel = sl_idx[has_any]
            g2_all[sel] = simulated.routed_cosines(
                mol_arr[sel], smis[sel], q_routed, pos_sims_by_e, {},
                neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=processes,
            )
        has_p = np.array([m_c in q_pos_only for m_c in sl_mol.tolist()], dtype=bool)
        if has_p.any():
            sel = sl_idx[has_p]
            g2_pos[sel] = simulated.routed_cosines(
                mol_arr[sel], smis[sel], q_pos_only, pos_sims_by_e, {},
                metric="hybrid", entropy_weight=0.5, processes=processes,
            )
        has_n = np.array([m_c in q_neg_only for m_c in sl_mol.tolist()], dtype=bool)
        if has_n.any():
            sel = sl_idx[has_n]
            g2_neg[sel] = simulated.routed_cosines(
                mol_arr[sel], smis[sel], q_neg_only, {}, {},
                neg_sims_by_key=neg_sims_by_k, metric="hybrid", entropy_weight=0.5, processes=processes,
            )

        # Exact spectrum-count-weighted routing matching simulated.routed_cosines to < 1e-12
        n_pos_by_m = np.array([sum(1 for e in q_routed.get(mi, ()) if e[4] != "N") for mi in range(len(mols))], dtype=np.float64)
        n_neg_by_m = np.array([sum(1 for e in q_routed.get(mi, ()) if e[4] == "N") for mi in range(len(mols))], dtype=np.float64)
        n_pos_row = n_pos_by_m[mol_arr]
        n_neg_row = n_neg_by_m[mol_arr]

        both_v2 = np.isfinite(g2_pos) & np.isfinite(g2_neg) & (n_pos_row > 0) & (n_neg_row > 0)
        if both_v2.any():
            wt_v2 = (n_pos_row[both_v2] * g2_pos[both_v2] + n_neg_row[both_v2] * g2_neg[both_v2]) / (n_pos_row[both_v2] + n_neg_row[both_v2])
            wt_err = float(np.max(np.abs(g2_all[both_v2] - wt_v2)))
            assert wt_err < 1e-12, f"{ds}: spectrum-count-weighted dual-mode parity failed ({wt_err})"

        # Mixed = GLACIER v2 pos + GLACIER v1 neg (exact spectrum-count-weighted mean!)
        v1_neg_hyb = np.where(
            df["glacier_neg_present"].to_numpy(bool),
            0.5 * (df["glacier_neg_cos"].to_numpy(np.float64) + df["glacier_neg_ent"].to_numpy(np.float64)),
            np.nan,
        )
        p_ok = (n_pos_row > 0.0) & np.isfinite(g2_pos)
        n_ok = (n_neg_row > 0.0) & np.isfinite(v1_neg_hyb)
        g_mixed = np.where(
            p_ok & n_ok,
            (n_pos_row * g2_pos + n_neg_row * v1_neg_hyb) / np.maximum(n_pos_row + n_neg_row, 1.0),
            np.where(p_ok, g2_pos, np.where(n_ok, v1_neg_hyb, np.nan)),
        )

        out[ds] = {
            "glacier_v2_pos": g2_pos,
            "glacier_v2_neg": g2_neg,
            "glacier_v2_hybrid": g2_all,
            "glacier_mixed_hybrid": g_mixed,
        }
        frames.append(
            pd.DataFrame(
                {
                    "dataset": ds,
                    "molecule_id": df["molecule_id"].to_numpy(),
                    "key": df["key"].to_numpy(),
                    "orig_row": df["orig_row"].to_numpy(np.int64),
                    "glacier_v2_pos": g2_pos.astype(np.float32),
                    "glacier_v2_neg": g2_neg.astype(np.float32),
                    "glacier_v2_hybrid": g2_all.astype(np.float32),
                    "glacier_mixed_hybrid": g_mixed.astype(np.float32),
                }
            )
        )
        log(f"  [{ds}] GLACIER v2 scored: {int(np.isfinite(g2_all[sl_idx]).sum()):,}/{len(sl_idx):,} shortlist rows")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_tbl = pa.Table.from_pandas(pd.concat(frames, ignore_index=True), preserve_index=False)
    out_tbl = out_tbl.replace_schema_metadata({"glacier_v2_cache_version": GLACIER_V2_CACHE_VERSION})
    pq.write_table(out_tbl, cache_path, compression="zstd")
    return out


def _load_ens4_dev(ds: str, df: pd.DataFrame, cache_dir: Path, threads: int, processes: int) -> np.ndarray:
    """Load exact Wave C1 `ens4_AB_ema` (`formate_equal`) cosines aligned to `df`."""
    from pipeline.results.flare_v2.scripts.eval_flare_v2 import _load_or_compute_ens4_cosines_for_dev

    if ds == "gnps_timstof_stress" and FV2_GNPS_ENS4_CACHE.is_file():
        arr = np.load(FV2_GNPS_ENS4_CACHE)
        if len(arr) == len(df):
            return arr.astype(np.float64)
    return _load_or_compute_ens4_cosines_for_dev(ds, df, cache_dir, threads=threads, processes=processes)


# ---------------------------------------------------------------------------------------------------
# Subcommand 2: `dev` (STRICT DEV FOLDS 0-4 OOF CV — ZERO CASMI!)
# ---------------------------------------------------------------------------------------------------

def run_dev_cv(args: argparse.Namespace) -> dict[str, Any]:
    """Fit & evaluate Wave D combiner candidates strictly via 5-fold OOF CV on unseen dev folds 0-4 (ZERO CASMI!)."""
    assert_casmi_lock(DEV_DATASETS, allow_external=False)
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fail-fast verification that installed ICEBERG checkpoints are bit-identical to the dev-score checkpoints
    iceberg_parity_info = {
        "inten_best": verify_iceberg_checkpoint_parity(ICEBERG_INTEN_SRC_CKPT, CKPT_ICEBERG_INTEN),
        "contr_last": verify_iceberg_checkpoint_parity(ICEBERG_CONTR_SRC_CKPT, CKPT_ICEBERG_CONTR),
    }

    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_casmi_lock(meta["dataset"].unique().tolist(), allow_external=False)
    meta = _attach_adduct_and_regime(meta, DEV_SPECTRA)
    meta["fold_str"] = meta["fold"].astype(str)

    # Load all 4 dev packs + Wave C1/C2/B/A channels
    fl_v1 = pq.read_table(FLARE_V1_DEV_SCORES).to_pandas()
    fl_v2_path = FLARE_V2_EMA_DEV_SCORES if args.flare_v2_tag == "ema" else FLARE_V2_BEST_DEV_SCORES
    fl_v2 = pq.read_table(fl_v2_path).to_pandas()
    ice_inten = pq.read_table(ICEBERG_INTEN_DEV_SCORES).to_pandas()
    ice_contr = pq.read_table(ICEBERG_CONTR_DEV_SCORES).to_pandas()

    dfs: dict[str, pd.DataFrame] = {}
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        df["t2_ens"] = (df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0
        df["ens4_AB_ema"] = _load_ens4_dev(ds, df, out_dir / "ens4_cache", args.threads, args.processes)
        for name, tbl, cols in (
            ("fl1", fl_v1, ["flare_score", "flare_maxsim"]),
            ("fl2", fl_v2, ["flare_score", "flare_score_legacy", "flare_score_fe", "flare_score_ma"]),
            ("ice_ib", ice_inten, ["iceberg_hybrid"]),
            ("ice_cl", ice_contr, ["iceberg_hybrid"]),
        ):
            sub = tbl[tbl["dataset"] == ds].reset_index(drop=True)
            assert len(sub) == len(df) and (sub["orig_row"].to_numpy() == df["orig_row"].to_numpy()).all()
            for c in cols:
                if c in sub.columns:
                    df[f"{name}__{c}"] = sub[c].to_numpy(np.float64)
        df["glacier_v1_hybrid"] = np.where(df["has_glacier"].to_numpy(bool), df["glacier_hybrid"].to_numpy(np.float64), np.nan)
        df["frag_loss_ana"] = df["frag"].to_numpy(np.float64) + df["ana"].to_numpy(np.float64)
        dfs[ds] = df

    g2_scores = _compute_or_load_glacier_v2_dev_scores(dfs, out_dir / "glacier_v2_dev_scores.parquet", processes=args.processes)
    for ds in DEV_DATASETS:
        for k, v in g2_scores[ds].items():
            dfs[ds][k] = v

    # Optional APRIOR shortlist-centered scores on dev
    aprior_model_path = Path(args.aprior_model) if args.aprior_model else None
    aprior_sha = None
    if aprior_model_path is not None:
        ap_mod = ApriorGBDTModel.load(aprior_model_path)
        aprior_sha = ap_mod.sha256
        sp_all = pq.read_table(DEV_SPECTRA, columns=["dataset", "molecule_id", "adduct"]).to_pandas()
        for ds in DEV_DATASETS:
            df = dfs[ds]
            pk = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["orig_row", "smiles"]).to_pandas()
            mols = sorted(df["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
            sp_ds = sp_all[sp_all["dataset"] == ds]
            sp_mol = np.array([mp[m] for m in sp_ds["molecule_id"].tolist() if m in mp], dtype=np.int64)
            sp_ad = [a for m, a in zip(sp_ds["molecule_id"].tolist(), sp_ds["adduct"].tolist()) if m in mp]
            ap_res = score_aprior_shortlist(
                ap_mod, mol_arr, sl_idx, pk["smiles"].iloc[sl_idx].astype(str).tolist(),
                {"mol": sp_mol, "adduct": sp_ad}, len(mols), processes=args.processes, log=log,
            )
            ap_full = np.zeros(len(df), dtype=np.float64)
            ap_full[sl_idx] = ap_res["aprior_centered"]
            df["aprior_centered"] = ap_full

    # Build combined shortlist arrays across all 4 dev datasets for clean 5-fold OOF CV
    cfg_ship = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg_ship.weights["formula"]), float(cfg_ship.weights["cosine"]), float(cfg_ship.weights["glacier"])

    # Compute exact 0.473 baseline (`W1_t2 + FLARE v1`) scores & target spectral std on dev folds 0-4
    for ds in DEV_DATASETS:
        df = dfs[ds]
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
        t2_c = df["t2_ens"].to_numpy(np.float64)
        fl1_sl = df["fl1__flare_score"].to_numpy(np.float64)[sl_idx]
        cos_0473, _ = blend_shortlist_cosines(
            t2_c, mol_arr, sl_idx, fl1_sl, len(mols),
            weight=FLARE_V1_LOCKED_W, scale=FLARE_V1_LOCKED_SCALE, renorm=FLARE_V1_LOCKED_RENORM,
            preserve_shortlist_mean=True,
        )
        g_v1_term = np.where(df["has_glacier"].to_numpy(bool), c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
        df["frozen_pf"] = df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64)
        df["spectral_0473_neural"] = b_w * cos_0473 + g_v1_term
        df["spectral_0473"] = df["spectral_0473_neural"] + df["frag_loss_ana"].to_numpy(np.float64)
        df["total_0473"] = df["frozen_pf"] + df["spectral_0473"]

    all_df = pd.concat([dfs[ds].assign(_ds=ds) for ds in DEV_DATASETS], ignore_index=True)
    sl_mask_all = all_df["in_shortlist"].to_numpy(bool)
    sl_df = all_df.loc[sl_mask_all].reset_index(drop=True)

    meta_mids = meta["molecule_id"].tolist()
    mid_to_i = {m: i for i, m in enumerate(meta_mids)}
    n_mol_all = len(meta_mids)
    sl_mol_all = sl_df["molecule_id"].map(mid_to_i).to_numpy(np.int64)
    regimes_all = meta["regime"].tolist()
    fold_strs = meta["fold_str"].to_numpy()
    is_dev04_mol = fold_strs != "external_check"
    is_np_mol = meta["dataset"].isin(NP_DATASETS).to_numpy(bool)

    # NP-balanced molecule weights: NP pooled (1,055 mols) gets 65% total weight, GNPS (2,347 mols) gets 35%
    n_np_04 = max(int((is_dev04_mol & is_np_mol).sum()), 1)
    n_gnps_04 = max(int((is_dev04_mol & (~is_np_mol)).sum()), 1)
    mol_weights = np.where(is_np_mol, 0.65 / n_np_04, 0.35 / n_gnps_04)
    mol_weights = np.where(is_dev04_mol, mol_weights, 0.0)

    fl2_preset_name = PRESET_COL_TO_NAME[args.flare_v2_preset_col]
    fl2_col = f"fl2__flare_score_{args.flare_v2_preset_col}"
    if fl2_col not in sl_df.columns:
        raise ValueError(f"Expected FLARE v2 column {fl2_col!r} (preset {fl2_preset_name!r}) in {fl_v2_path}")

    def _eval_pack_totals(tot_by_ds: dict[str, np.ndarray]) -> dict[str, tuple[pd.Series, pd.Series]]:
        out_c: dict[str, tuple[pd.Series, pd.Series]] = {}
        for cond in ("nolib", "twins", "noref"):
            lib_col = None if cond == "nolib" else f"lib_{cond}_any"
            ps, rrs = [], []
            for ds in DEV_DATASETS:
                pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
                p_s, rr_s = eval_scores_on_pack(dfs[ds], tot_by_ds[ds], pop_mids, lib_col=lib_col)
                ps.append(p_s)
                rrs.append(rr_s)
            out_c[cond] = (pd.concat(ps), pd.concat(rrs))
        return out_c

    def _compute_ice_bf_scale(g_arr: np.ndarray, ice_arr: np.ndarray | None, mask_m: np.ndarray) -> float:
        if ice_arr is None:
            return 1.0
        g_s = scv2.mean_within_mol_std(g_arr, sl_mol_all, n_mol_all, valid_mol_mask=mask_m)
        i_s = scv2.mean_within_mol_std(ice_arr, sl_mol_all, n_mol_all, valid_mol_mask=mask_m)
        return float(g_s / max(i_s, 1e-8)) if (np.isfinite(g_s) and np.isfinite(i_s) and g_s > 0.0) else 1.0

    def _oof_eval_candidate(
        *,
        family: str,
        glacier_col: str,
        channels: list[str],
        iceberg_col: str | None,
        iceberg_bf: bool,
        aprior_w: float = 0.0,
    ) -> tuple[dict[str, tuple[pd.Series, pd.Series]], dict[str, Any], dict[str, Any]]:
        has_fla_ch = "frag_loss_ana" in channels
        ch_all: dict[str, np.ndarray] = {
            "ranker": sl_df["ens4_AB_ema"].to_numpy(np.float64),
            "glacier": sl_df[glacier_col].to_numpy(np.float64),
            "flare_v1": sl_df["fl1__flare_score"].to_numpy(np.float64),
            "flare_v2": sl_df[fl2_col].to_numpy(np.float64),
        }
        fla_sl = sl_df["frag_loss_ana"].to_numpy(np.float64)
        if has_fla_ch:
            ch_all["frag_loss_ana"] = fla_sl
        if iceberg_col is not None:
            ch_all["iceberg"] = sl_df[iceberg_col].to_numpy(np.float64)
        ap_all = sl_df["aprior_centered"].to_numpy(np.float64) if "aprior_centered" in sl_df.columns else None

        # Keep target_std strictly locked to 0.473 spectral std (exact 0% shrinkage relative to 0.473),
        # while anchoring shortlist mean to stage.py's exact base_spectral_short boundary!
        # When "frag_loss_ana" is omitted from channels, frag_loss_ana stays 100% FROZEN at shipped weight 1.0!
        target_std_ref = sl_df["spectral_0473" if has_fla_ch else "spectral_0473_neural"].to_numpy(np.float64)
        mean_anchor_sp = compute_mean_anchor_spectral(
            ch_all["ranker"], ch_all["glacier"], fla_sl if has_fla_ch else None, b_w=b_w, c_w=c_w,
        )
        frozen_pf_all = sl_df["frozen_pf"].to_numpy(np.float64) + (0.0 if has_fla_ch else fla_sl)
        ans_all = sl_df["is_answer"].to_numpy(bool)
        fl1_aw = "legacy" if "flare_v1" in channels else None
        fl2_aw = fl2_preset_name if "flare_v2" in channels else None

        # 5-fold OOF predictions strictly on dev folds 0-4 (ice_bf_scale fitted inside each fold on tr_m!)
        oof_new_sp = mean_anchor_sp.copy()
        fold_cfgs: dict[str, Any] = {}
        for fold_id in ("0", "1", "2", "3", "4"):
            val_m = fold_strs == fold_id
            tr_m = is_dev04_mol & (~val_m)
            fold_bf_scale = _compute_ice_bf_scale(ch_all["glacier"], ch_all.get("iceberg"), tr_m) if iceberg_bf else 1.0
            f_cfg = scv2.fit_combiner_v2(
                sl_mol_all, n_mol_all, channels, ch_all, target_std_ref, frozen_pf_all, ans_all, regimes_all, tr_m,
                family=family, mol_sample_weights=mol_weights,
                iceberg_backfill_into_glacier=iceberg_bf, iceberg_backfill_scale=fold_bf_scale,
                flare_mode="combined", flare_v1_adduct_weights=fl1_aw, flare_v2_adduct_weights=fl2_aw,
            )
            f_cfg["aprior_weight"] = float(aprior_w)
            pred_sp, _ = scv2.apply_combiner(
                f_cfg, sl_mol_all, np.arange(len(sl_df), dtype=np.int64), n_mol_all,
                ch_all, mean_anchor_sp, regimes_all, aprior_short=ap_all,
            )
            val_rows = val_m[sl_mol_all]
            oof_new_sp[val_rows] = pred_sp[val_rows]
            fold_cfgs[fold_id] = f_cfg

        # Full dev folds 0-4 fit (used for external_check rows inside dev summary & final lock!)
        full_bf_scale = _compute_ice_bf_scale(ch_all["glacier"], ch_all.get("iceberg"), is_dev04_mol) if iceberg_bf else 1.0
        full_cfg = scv2.fit_combiner_v2(
            sl_mol_all, n_mol_all, channels, ch_all, target_std_ref, frozen_pf_all, ans_all, regimes_all, is_dev04_mol,
            family=family, mol_sample_weights=mol_weights,
            iceberg_backfill_into_glacier=iceberg_bf, iceberg_backfill_scale=full_bf_scale,
            flare_mode="combined", flare_v1_adduct_weights=fl1_aw, flare_v2_adduct_weights=fl2_aw,
            provenance={"glacier_col": glacier_col, "iceberg_col": iceberg_col, "flare_v2_col": fl2_col, "flare_v2_preset": fl2_preset_name, "frozen_frag_loss_ana": not has_fla_ch},
        )
        full_cfg["aprior_weight"] = float(aprior_w)
        full_sp, full_stats = scv2.apply_combiner(
            full_cfg, sl_mol_all, np.arange(len(sl_df), dtype=np.int64), n_mol_all,
            ch_all, mean_anchor_sp, regimes_all, aprior_short=ap_all,
        )
        # Also report pure-spectral shrinkage strictly relative to 0.473 spectral std on dev folds 0-4
        pure_sp = full_sp - (float(aprior_w) * ap_all if (ap_all is not None and float(aprior_w) > 0.0) else 0.0)
        std_new_dev04 = scv2.mean_within_mol_std(pure_sp, sl_mol_all, n_mol_all, valid_mol_mask=is_dev04_mol)
        std_0473_dev04 = scv2.mean_within_mol_std(target_std_ref, sl_mol_all, n_mol_all, valid_mol_mask=is_dev04_mol)
        full_stats["mean_std_0473_dev04"] = round(float(std_0473_dev04), 4)
        full_stats["mean_std_new_dev04"] = round(float(std_new_dev04), 4)
        full_stats["shrinkage_vs_0473_pct"] = round(float(100.0 * (1.0 - std_new_dev04 / max(std_0473_dev04, 1e-12))), 3)

        ext_rows = (~is_dev04_mol)[sl_mol_all]
        oof_new_sp[ext_rows] = full_sp[ext_rows]

        # Reassemble per-dataset totals (keeping non-shortlist rows untouched at frozen_pf + b_w * ens4)
        tot_by_ds: dict[str, np.ndarray] = {}
        cur = 0
        for ds in DEV_DATASETS:
            df = dfs[ds]
            in_sl = df["in_shortlist"].to_numpy(bool)
            n_sl = int(in_sl.sum())
            tot = df["frozen_pf"].to_numpy(np.float64) + b_w * df["ens4_AB_ema"].to_numpy(np.float64)
            extra_fla = 0.0 if has_fla_ch else df["frag_loss_ana"].to_numpy(np.float64)[in_sl]
            tot[in_sl] = df["frozen_pf"].to_numpy(np.float64)[in_sl] + extra_fla + oof_new_sp[cur : cur + n_sl]
            tot_by_ds[ds] = tot
            cur += n_sl
        return _eval_pack_totals(tot_by_ds), full_cfg, full_stats

    rng = np.random.default_rng(0)
    base_0473 = _eval_pack_totals({ds: dfs[ds]["total_0473"].to_numpy(np.float64) for ds in DEV_DATASETS})

    # Candidate grid across:
    #   - Neural-only (frozen frag_loss_ana = 1.0, preventing analogue-library inflation!) vs free frag_loss_ana
    #   - GLACIER v1 vs v2 vs mixed (zero sunk-cost bias!)
    #   - FLARE v2-only vs FLARE v1+v2
    #   - ICEBERG off vs backfill (inten_best) vs ensemble (inten_best / contr_last)
    candidates: list[tuple[str, dict[str, Any]]] = [
        # Neural-only (frag_loss_ana frozen at shipped 1.000)
        ("lin_n_g1_fl12_bf", dict(family="linear_vp", glacier_col="glacier_v1_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
        ("lin_n_g2_fl12_bf", dict(family="linear_vp", glacier_col="glacier_v2_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
        ("lin_n_gmix_fl12_bf", dict(family="linear_vp", glacier_col="glacier_mixed_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
        ("lin_n_g2_fl2_bf", dict(family="linear_vp", glacier_col="glacier_v2_hybrid", channels=["ranker", "glacier", "flare_v2"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
        ("lin_n_g2_fl12_nobf", dict(family="linear_vp", glacier_col="glacier_v2_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2"], iceberg_col=None, iceberg_bf=False)),
        ("lin_n_g1_fl12_nobf", dict(family="linear_vp", glacier_col="glacier_v1_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2"], iceberg_col=None, iceberg_bf=False)),
        ("lin_n_g2_fl12_ice_ib", dict(family="linear_vp", glacier_col="glacier_v2_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2", "iceberg"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
        ("lin_n_g2_fl12_ice_cl", dict(family="linear_vp", glacier_col="glacier_v2_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2", "iceberg"], iceberg_col="ice_cl__iceberg_hybrid", iceberg_bf=True)),
        # Free frag_loss_ana ablation (explicit comparison showing analogue-term inflation)
        ("lin_fla_g1_fl12_bf", dict(family="linear_vp", glacier_col="glacier_v1_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2", "frag_loss_ana"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
        ("lin_fla_g2_fl12_bf", dict(family="linear_vp", glacier_col="glacier_v2_hybrid", channels=["ranker", "glacier", "flare_v1", "flare_v2", "frag_loss_ana"], iceberg_col="ice_ib__iceberg_hybrid", iceberg_bf=True)),
    ]

    results: dict[str, Any] = {}
    cfgs_by_name: dict[str, dict[str, Any]] = {}
    evals_by_name: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {}

    for cname, kw in candidates:
        ev, cfg_c, st_c = _oof_eval_candidate(**kw)
        evals_by_name[cname] = ev
        cfgs_by_name[cname] = cfg_c
        results[cname] = {
            "spec": kw,
            "stats": st_c,
            "weights": cfg_c["global_weights"],
            "global_renorm": cfg_c["global_renorm"],
            **{
                cond: summarize_dev_slices(meta, base_0473[cond][1], base_0473[cond][0], ev[cond][1], ev[cond][0], rng)
                for cond in ("nolib", "twins", "noref")
            },
        }
        d_np = results[cname]["nolib"]["np_folds_0_4_only"]["diff"]
        d_env = results[cname]["nolib"]["enveda_natural_products"]["diff"]
        log(f"  [{cname:24s}] OOF dev04 nolib vs 0.473: NP={d_np:+.4f}, Enveda={d_env:+.4f}, shrink_vs_0473={st_c['shrinkage_vs_0473_pct']}%")

    # Select winning linear_vp configuration strictly by NP folds 0-4 nolib MRR@25 (with tie-break on dev_folds_0_4_only)
    best_lin = max(
        [n for n, _ in candidates],
        key=lambda n: (results[n]["nolib"]["np_folds_0_4_only"]["variant"], results[n]["nolib"]["dev_folds_0_4_only"]["variant"]),
    )
    best_lin_spec = dict(results[best_lin]["spec"])

    # Evaluate Candidate 2 (`context_vp`) on the winning channel/glacier set
    ctx_spec = {**best_lin_spec, "family": "context_vp"}
    ctx_ev, ctx_cfg, ctx_st = _oof_eval_candidate(**ctx_spec)
    ctx_name = f"ctx__{best_lin}"
    evals_by_name[ctx_name] = ctx_ev
    cfgs_by_name[ctx_name] = ctx_cfg
    results[ctx_name] = {
        "spec": ctx_spec,
        "stats": ctx_st,
        "regime_weights": ctx_cfg["regime_weights"],
        "vs_0473": {
            cond: summarize_dev_slices(meta, base_0473[cond][1], base_0473[cond][0], ctx_ev[cond][1], ctx_ev[cond][0], rng)
            for cond in ("nolib", "twins", "noref")
        },
        "vs_best_linear": {
            cond: summarize_dev_slices(meta, evals_by_name[best_lin][cond][1], evals_by_name[best_lin][cond][0], ctx_ev[cond][1], ctx_ev[cond][0], rng)
            for cond in ("nolib", "twins", "noref")
        },
    }
    # Gate: select context_vp ONLY if it beats linear_vp on NP folds 0-4 AND Enveda AND non-[M+H]+ without hurting PubChem-only
    vs_lin_nl = results[ctx_name]["vs_best_linear"]["nolib"]
    ctx_wins = (
        vs_lin_nl["np_folds_0_4_only"]["diff"] > 0.0010
        and vs_lin_nl["enveda_natural_products"]["diff"] >= 0.0
        and vs_lin_nl["adduct_non_mh"]["diff"] > 0.0
        and vs_lin_nl["dev_pubchem_only"]["diff"] >= -0.0010
    )
    winner_name = ctx_name if ctx_wins else best_lin
    winner_spec = ctx_spec if ctx_wins else best_lin_spec
    winner_cfg = cfgs_by_name[winner_name]
    winner_ev = evals_by_name[winner_name]

    # Optional APRIOR ablation strictly on dev folds 0-4 (comparing EVERY w_ap against FROZEN w = 0.0 baseline!)
    aprior_ablation: dict[str, Any] = {}
    chosen_ap_w = 0.0
    if aprior_model_path is not None:
        base_winner_cfg = winner_cfg
        base_winner_ev = winner_ev
        winner_cfg, winner_ev, chosen_ap_w, aprior_ablation = select_aprior_weight(
            base_winner_cfg,
            base_winner_ev,
            (0.25, 0.50, 1.0, 1.5, 2.0),
            eval_fn=lambda w_ap: _oof_eval_candidate(**winner_spec, aprior_w=w_ap),
            compare_fn=lambda ev_base, ev_cand: summarize_dev_slices(
                meta, ev_base["nolib"][1], ev_base["nolib"][0], ev_cand["nolib"][1], ev_cand["nolib"][0], rng,
            ),
        )

    # Explicitly persist FLARE mode & adduct-weight presets before saving (verified by scv2.validate_config)
    winner_cfg["flare_mode"] = "combined"
    winner_cfg["flare_v1_adduct_weights"] = "legacy" if "flare_v1" in winner_cfg["channels"] else None
    winner_cfg["flare_v2_adduct_weights"] = fl2_preset_name if "flare_v2" in winner_cfg["channels"] else None

    # Save locked combiner_v2.json + dev_locked.json
    comb_path = Path(args.combiner_out) if getattr(args, "combiner_out", "") else (out_dir / "combiner_v2.json")
    comb_sha = scv2.save_config(winner_cfg, comb_path)

    g_col = winner_spec["glacier_col"]
    g_pos_ckpt = CKPT_GLACIER_V2_POS if g_col in ("glacier_v2_hybrid", "glacier_mixed_hybrid") else CKPT_GLACIER_V1_POS
    g_neg_ckpt = CKPT_GLACIER_V2_NEG if g_col == "glacier_v2_hybrid" else CKPT_GLACIER_V1_NEG
    ice_ckpt = None
    ice_parity_locked = None
    if winner_spec.get("iceberg_col") == "ice_ib__iceberg_hybrid":
        ice_ckpt = CKPT_ICEBERG_INTEN
        ice_parity_locked = iceberg_parity_info["inten_best"]
    elif winner_spec.get("iceberg_col") == "ice_cl__iceberg_hybrid":
        ice_ckpt = CKPT_ICEBERG_CONTR
        ice_parity_locked = iceberg_parity_info["contr_last"]
    fl2_ckpt = CKPT_FLARE_V2_EMA if args.flare_v2_tag == "ema" else CKPT_FLARE_V2_BEST
    uses_fl1 = "flare_v1" in winner_cfg["channels"]
    uses_fl2 = "flare_v2" in winner_cfg["channels"]

    dev_locked = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "winner_name": winner_name,
        "winner_family": winner_cfg["family"],
        "winner_spec": winner_spec,
        "winner_uses_flare_v1": bool(uses_fl1),
        "winner_uses_flare_v2": bool(uses_fl2),
        "flare_mode": winner_cfg["flare_mode"],
        "flare_v1_adduct_weights": winner_cfg["flare_v1_adduct_weights"],
        "flare_v2_adduct_weights": winner_cfg["flare_v2_adduct_weights"],
        "combiner_v2_path": str(comb_path.resolve()),
        "combiner_v2_sha256": comb_sha,
        "weight_set": ENS4_SET,
        "flare_v1_checkpoint": str(CKPT_FLARE_V1.resolve()),
        "flare_v1_sha256": file_sha256(CKPT_FLARE_V1),
        "flare_v2_checkpoint": str(fl2_ckpt.resolve()) if uses_fl2 else None,
        "flare_v2_sha256": file_sha256(fl2_ckpt) if uses_fl2 else None,
        "glacier_col": g_col,
        "glacier_pos_checkpoint": str(g_pos_ckpt.resolve()),
        "glacier_pos_sha256": file_sha256(g_pos_ckpt),
        "glacier_neg_checkpoint": str(g_neg_ckpt.resolve()),
        "glacier_neg_sha256": file_sha256(g_neg_ckpt),
        "iceberg_checkpoint": str(ice_ckpt.resolve()) if ice_ckpt else None,
        "iceberg_sha256": file_sha256(ice_ckpt) if ice_ckpt else None,
        "iceberg_mode": "ensemble" if "iceberg" in winner_cfg["channels"] else ("backfill" if winner_cfg["iceberg_backfill_into_glacier"] else None),
        **(ICEBERG_LOCKED_SETTINGS if ice_ckpt else {}),
        "iceberg_checkpoint_parity": ice_parity_locked,
        "iceberg_all_checkpoints_parity": iceberg_parity_info,
        "aprior_enabled": bool(chosen_ap_w > 0.0),
        "aprior_weight": float(chosen_ap_w),
        "aprior_model_path": str(aprior_model_path.resolve()) if (aprior_model_path and chosen_ap_w > 0.0) else None,
        "aprior_model_sha256": aprior_sha if (aprior_model_path and chosen_ap_w > 0.0) else None,
    }
    locked_path = Path(args.dev_locked)
    locked_path.parent.mkdir(parents=True, exist_ok=True)
    locked_path.write_text(json.dumps(dev_locked, indent=2) + "\n")

    report = {
        "dev_locked": dev_locked,
        "seconds": round(time.monotonic() - t0, 1),
        "candidates": results,
        "aprior_ablation": aprior_ablation,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Wave D dev folds 0-4 evaluation DONE -> {out_json} & locked -> {locked_path}")
    return report


# ---------------------------------------------------------------------------------------------------
# Subcommand 3: `external` (STRICTLY LOCKED — ONE READ AFTER DEV LOCK!)
# ---------------------------------------------------------------------------------------------------

def run_external_locked(args: argparse.Namespace) -> dict[str, Any]:
    """ONE Locked External Check on CASMI 2022 transfer & CASMI 2017 using ONLY verified `dev_locked.json`."""
    if not args.external:
        raise SystemExit("STRICT CASMI LOCK: --external is required for external CASMI evaluation")
    locked = verify_dev_locked_for_external(Path(args.dev_locked))
    comb_cfg, comb_sha = scv2.load_config(Path(locked["combiner_v2_path"]), expected_sha256=locked["combiner_v2_sha256"])
    ap_mod = (
        ApriorGBDTModel.load(Path(locked["aprior_model_path"]), expected_sha256=locked["aprior_model_sha256"])
        if locked.get("aprior_enabled") and locked.get("aprior_model_path")
        else None
    )

    from pipeline.iceberg import scorer as ice_scorer
    from pipeline.isomer_rank.reference import Reference
    from pipeline.results.flare.scripts import eval_flare_external as EFE
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

    t0 = time.monotonic()
    ref = Reference()
    neg_master = EFE._load_casmi_neg_sims()
    s3_sha = file_sha256(CKPT_GLACIER_V1_POS)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]
    cfg_ship = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg_ship.weights["formula"]), float(cfg_ship.weights["cosine"]), float(cfg_ship.weights["glacier"])
    rng = np.random.default_rng(0)

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "dev_locked_path": str(Path(args.dev_locked).resolve()),
        "combiner_v2_sha256": comb_sha,
        "winner_name": locked["winner_name"],
        "winner_family": locked["winner_family"],
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"=== ONE LOCKED EXTERNAL CHECK on {ds} ===")
        base_df = pd.read_parquet(EXT_BASELINE_DIR / f"ext_casmi_clean_w1__{ds}.parquet")
        if "case_id" in base_df.columns:
            base_df = base_df.set_index("case_id")
        pop_index = base_df.index
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        slices = EFE._external_slices(ds, base_df)

        df_t2 = EFE._load_t2_cross_pack(ds, args.processes)
        orig_rows = df_t2["orig_row"].to_numpy(np.int64)
        c_a = RV22_COSINES / "v2v2_A_best_ema" / ds
        c_b = RV22_COSINES / "v2v2_B_best_ema" / ds
        cos_a = np.nan_to_num(cosine_cache.Cache(c_a).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_b = np.nan_to_num(cosine_cache.Cache(c_b).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_s67_fe = np.nan_to_num(cosine_cache.Cache(resolve_cosine_cache("sim67", ds)).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        cos_f30_fe = np.nan_to_num(cosine_cache.Cache(resolve_cosine_cache("final30B", ds)).combine("formate_equal", pooling="weighted-mean")[orig_rows], nan=0.0)
        e4_c = (cos_a + cos_b + cos_s67_fe + cos_f30_fe) / 4.0
        t2_c = df_t2["t2_ens"].to_numpy(np.float64)

        g_v1, libs_t2, _ = EFE._compute_glacier_and_libs(ds, df_t2, ref, neg_master, s3_sha, rel_sha, None, args.processes)
        mols = sorted(df_t2["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df_t2["molecule_id"].map(mp).to_numpy(np.int64)
        fr = df_t2["formula_rank"].to_numpy(np.int64)
        in_sl = df_t2["in_shortlist"].to_numpy(bool)
        sl_idx = np.flatnonzero(in_sl)
        is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(df_t2["molecule_id"].tolist(), df_t2["key"].tolist())], dtype=bool)

        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        spec_path = Path(inp["spectra"])
        spec_r = stage.read_spectra(spec_path, mols, ranker_columns=True)
        sl_smis = df_t2["smiles"].iloc[sl_idx].astype(str).tolist()
        regimes = scv2.molecule_regimes_from_spectra(spec_r, len(mols))

        # Dispatch GLACIER strictly on the dev-locked winner_spec['glacier_col'] (v1 / v2 / mixed)!
        g_col_locked = str(locked["winner_spec"]["glacier_col"])
        g_active = _compute_external_glacier_scores(
            g_col_locked,
            g_v1,
            spec_path,
            mols,
            mol_arr,
            in_sl,
            df_t2["smiles"].astype(str).to_numpy(),
            neg_master,
            locked.get("glacier_pos_sha256"),
            locked.get("glacier_neg_sha256"),
            processes=args.processes,
        )

        # Score FLARE strictly using the persisted adduct-weight presets & mode in combiner_v2.json!
        comb_ch_set = set(comb_cfg["channels"])
        fl_mode = str(comb_cfg["flare_mode"])
        fl_col_key = "flare_maxsim" if fl_mode == "maxsim" else "flare_score"
        fl1_aw = comb_cfg["flare_v1_adduct_weights"]
        fl2_aw = comb_cfg["flare_v2_adduct_weights"]

        fl_ckpts: list[Path] = [Path(locked["flare_v1_checkpoint"])]
        fl_aws: list[str] = ["legacy"]  # index 0 always serves 0.473 baseline (legacy)
        idx_fl1_wd: int | None = None
        if "flare_v1" in comb_ch_set:
            if fl1_aw == "legacy":
                idx_fl1_wd = 0
            else:
                idx_fl1_wd = len(fl_ckpts)
                fl_ckpts.append(Path(locked["flare_v1_checkpoint"]))
                fl_aws.append(str(fl1_aw))
        idx_fl2_wd: int | None = None
        if "flare_v2" in comb_ch_set:
            if not locked.get("flare_v2_checkpoint"):
                raise RuntimeError("combiner_v2 includes 'flare_v2' channel, but dev_locked.json has no flare_v2_checkpoint")
            idx_fl2_wd = len(fl_ckpts)
            fl_ckpts.append(Path(locked["flare_v2_checkpoint"]))
            fl_aws.append(str(fl2_aw))

        fl_res_list = score_shortlist_multi(
            fl_ckpts,
            mol_arr, sl_idx, sl_smis, spec_r, len(mols),
            adduct_weights_tables=fl_aws,
            pooling="weighted-mean", device="cpu", threads=args.threads, processes=args.processes, log=log,
        )
        fl1_sl_0473 = fl_res_list[0]["flare_score"]
        fl1_sl_wd = fl_res_list[idx_fl1_wd][fl_col_key] if idx_fl1_wd is not None else None
        fl2_sl_wd = fl_res_list[idx_fl2_wd][fl_col_key] if idx_fl2_wd is not None else None

        # Optional ICEBERG scoring on CPU using EXACT locked settings & g_active!
        ice_sl = None
        if locked.get("iceberg_checkpoint"):
            ice_sl, _ = ice_scorer.score_shortlist(
                Path(locked["iceberg_checkpoint"]), spec_path, mols, mol_arr, sl_idx, sl_smis,
                mode=str(locked.get("iceberg_mode") or "backfill"),
                glacier_scores=g_active,
                instrument=str(locked["iceberg_instrument"]),
                metric=str(locked["iceberg_metric"]),
                entropy_weight=float(locked["iceberg_entropy_weight"]),
                energy_match=bool(locked["iceberg_energy_match"]),
                null_energy=str(locked["iceberg_null_energy"]),
                max_nodes=int(locked["iceberg_max_nodes"]),
                device="cpu", threads=args.threads, log=log,
            )

        # Optional APRIOR scoring on CPU
        ap_sl = None
        if ap_mod is not None:
            ap_res = score_aprior_shortlist(ap_mod, mol_arr, sl_idx, sl_smis, spec_r, len(mols), processes=args.processes, log=log)
            ap_sl = ap_res["aprior_centered"]

        frozen_pf = df_t2["prior"].to_numpy(np.float64) + a_w * df_t2["formula_llr"].to_numpy(np.float64)
        fla = df_t2["frag"].to_numpy(np.float64) + df_t2["ana"].to_numpy(np.float64)
        g_term_v1 = np.where(np.isfinite(g_v1), c_w * g_v1, 0.0)
        v1_t2_cos, _ = blend_shortlist_cosines(
            t2_c, mol_arr, sl_idx, fl1_sl_0473, len(mols),
            weight=FLARE_V1_LOCKED_W, scale=FLARE_V1_LOCKED_SCALE, renorm=FLARE_V1_LOCKED_RENORM,
        )
        tot_w1_t2 = frozen_pf + b_w * t2_c + g_term_v1 + fla
        tot_0473 = frozen_pf + b_w * v1_t2_cos + g_term_v1 + fla
        tot_ens4 = frozen_pf + b_w * e4_c + g_term_v1 + fla

        # Shortlist mean anchor matches stage.py bit-for-bit (preserving frozen frag_loss_ana=1.0 when omitted from channels!)
        has_fla_ch = "frag_loss_ana" in comb_ch_set
        mean_anchor_sp = compute_mean_anchor_spectral(
            e4_c[sl_idx], g_active[sl_idx], fla[sl_idx] if has_fla_ch else None, b_w=b_w, c_w=c_w,
        )
        ch_vals: dict[str, np.ndarray] = {
            "ranker": e4_c[sl_idx],
            "glacier": g_active[sl_idx],
        }
        if has_fla_ch:
            ch_vals["frag_loss_ana"] = fla[sl_idx]
        if fl1_sl_wd is not None:
            ch_vals["flare_v1"] = fl1_sl_wd
        if fl2_sl_wd is not None:
            ch_vals["flare_v2"] = fl2_sl_wd
        if ice_sl is not None:
            ch_vals["iceberg"] = ice_sl
        new_sp_sl, cv2_stats = scv2.apply_combiner(
            comb_cfg, mol_arr, sl_idx, len(mols), ch_vals, mean_anchor_sp, regimes, aprior_short=ap_sl,
        )
        tot_wave_d = frozen_pf + b_w * e4_c
        tot_wave_d[sl_idx] = frozen_pf[sl_idx] + (0.0 if has_fla_ch else fla[sl_idx]) + new_sp_sl

        evals = {}
        for name, tot_v in (("W1_t2", tot_w1_t2), ("W1_t2_flare_v1", tot_0473), ("W1_ens4_AB_ema", tot_ens4), ("wave_d", tot_wave_d)):
            evals[name] = {
                "nolib": EFE._rank_scores(mol_arr, mols, tot_v, fr, is_ans, pop_index, lib_v=None),
                "twins": EFE._rank_scores(mol_arr, mols, tot_v, fr, is_ans, pop_index, lib_v=libs_t2["twins_raw"]),
                "noref": EFE._rank_scores(mol_arr, mols, tot_v, fr, is_ans, pop_index, lib_v=libs_t2["noref_raw"]),
            }

        comps: dict[str, Any] = {}
        for cond in ("nolib", "twins", "noref"):
            comps[cond] = {}
            for bname in ("W1_t2", "W1_t2_flare_v1", "W1_ens4_AB_ema"):
                comps[cond][f"vs_{bname}"] = {
                    sn: paired_stats(
                        evals[bname][cond][1].reindex(sidx).to_numpy(float),
                        evals["wave_d"][cond][1].reindex(sidx).to_numpy(float),
                        evals[bname][cond][0].reindex(sidx).to_numpy(float),
                        evals["wave_d"][cond][0].reindex(sidx).to_numpy(float),
                        rng,
                    )
                    for sn, sidx in slices.items()
                }
        report["datasets"][ds] = {
            "slice_counts": {k: int(len(v)) for k, v in slices.items()},
            "combiner_v2_stats": cv2_stats,
            "comparisons": comps,
        }

    report["total_seconds"] = round(time.monotonic() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    log(f"LOCKED EXTERNAL CHECK DONE in {report['total_seconds']}s -> {out_p}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check-inputs", help="Phase-1 dry-run schema & alignment audit across all 4 waves' dev caches (ZERO CASMI!)")
    p_chk.add_argument("--aprior-data", default=str(WORK_OUT_DEFAULT / "aprior_data" / "aprior_molecules.parquet"))
    p_chk.add_argument("--aprior-model", default=str(WORK_OUT_DEFAULT / "aprior_model" / "aprior_model.json.gz"))
    p_chk.add_argument("--out-json", default="")

    p_dev = sub.add_parser("dev", help="Strict Dev Folds 0-4 OOF CV & model lock (ZERO CASMI!)")
    p_dev.add_argument("--out-dir", default=str(WORK_OUT_DEFAULT))
    p_dev.add_argument("--combiner-out", default="", help="optional explicit output path for locked combiner_v2.json")
    p_dev.add_argument("--dev-locked", default=str(WORK_OUT_DEFAULT / "dev_locked.json"))
    p_dev.add_argument("--out-json", default=str(WORK_OUT_DEFAULT / "combiner_v2_dev.json"))
    p_dev.add_argument("--flare-v2-tag", default="ema", choices=("ema", "best"))
    p_dev.add_argument("--flare-v2-preset-col", default="legacy", choices=("legacy", "fe", "ma"))
    p_dev.add_argument("--aprior-model", default="")
    p_dev.add_argument("--threads", type=int, default=16)
    p_dev.add_argument("--processes", type=int, default=12)

    p_ext = sub.add_parser("external", help="ONE locked external CASMI check (REQUIRES --external + verified --dev-locked)")
    p_ext.add_argument("--external", action="store_true", help="Explicitly unlock CASMI after dev_locked.json is verified")
    p_ext.add_argument("--dev-locked", required=True)
    p_ext.add_argument("--out-json", default=str(WORK_OUT_DEFAULT / "combiner_v2_external.json"))
    p_ext.add_argument("--threads", type=int, default=16)
    p_ext.add_argument("--processes", type=int, default=12)

    args = ap.parse_args()
    if args.cmd == "check-inputs":
        rep = check_inputs(
            aprior_data=Path(args.aprior_data) if args.aprior_data else None,
            aprior_model=Path(args.aprior_model) if args.aprior_model else None,
        )
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "dev":
        run_dev_cv(args)
    elif args.cmd == "external":
        run_external_locked(args)


if __name__ == "__main__":
    main()
