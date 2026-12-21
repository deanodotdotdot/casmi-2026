"""Frozen, tamper-proof Multi-Agent Judge (`pipeline/evaluation/judge.py`).

Implements `muse-swarm` Takeaways #1, #2, and #9:
  - One canonical evaluator matching the real `wave_d_s4` / `v3.1` ranking math (`scv2.apply_combiner`
    + `score.order`). Workers propose arrangements, hooks, or ranked directories; `judge.py` scores
    them against the frozen champion baseline across all 16 mandatory slices with 10,000-rep paired
    bootstrap 95% CIs and decides `KEEP`, `DROP`, or `INCONCLUSIVE`.
  - Automatically logs every judged run into `../mass-spec-swarm/runs.jsonl` (via `scripts/swarm_status.py`
    schema under `fcntl.flock`) so `scripts/swarm_status.py` stays live across all agents.
  - Enforces a hard CASMI lock: refuses any CASMI dataset unless both `--casmi-locked` and a non-empty
    `--reviewer-pass-record` file are supplied.

Subcommands:
  cube             Fast feature-cube scoring (`--tier fast` <3s, `--tier dev04` <10s across noref/twins/nolib)
  dirs             Score live `stage.run()` output directories (`--noref-dir`, `--twins-dir`, `--nolib-dir`)
  lao              Track 2 Leave-Answer-Out Condition A (Harm H) + Condition B (Gain G) + Net@25%/35% gate
  freeze-baseline  Freeze a preset or spec as a named baseline inside a writable dev04_cube

Usage examples:
  .venv/bin/python -I pipeline/evaluation/judge.py cube --tier fast --preset wave_d_s4 --no-log
  .venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 --preset v31_r6_fl31B_v2_t2q_zref --branch exp-v31 --track track3
  .venv/bin/python -I pipeline/evaluation/judge.py cube --tier fast --preset wave_d_s4 --override light_lib_cutoff=0.85 --branch exp-t1a --track track1
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import combiner, score, scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS

CUT = 25
BOOT = 10000
BOOT_SEED = 20261128
BOARD_IN_DB_WEIGHT = 0.635
BOARD_MISSING_DB_WEIGHT = 0.365
TIMSBENCH_SEVERE_REGRESSION_FLOOR = -0.025
ENS4_WEIGHT_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
DEFAULT_COMBINER_V2 = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

SLICE_ORDER: tuple[str, ...] = (
    "np_0_4",
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "gnps_0_4",
    "dev_0_4",
    "np_annotated",
    "np_pubchem_only",
    "dev_annotated",
    "dev_pubchem_only",
    "np_light_le348",
    "np_heavy_gt348",
    "enveda_light_le348",
    "enveda_heavy_gt348",
    "np_na_k",
    "np_formate_cl",
)
# Report-only slices: by the answer's element class (CHO: carbon, hydrogen and oxygen only; CHNO: those and nitrogen),
# the molecules measured in both polarities, and the molecules seen as one adduct only. `decide_verdict` does not read
# them, so the frozen verdict rules stay as they are. They show where a change lands: on the natural-product folds CHO
# molecules hold most of the lost score, and the library's wrong promotions cost the most on molecules with both
# polarities (pipeline/results/weakness_map). The roadmap's gates name them (pipeline/docs/three_track_roadmap.md).
REPORT_ONLY_SLICES: tuple[str, ...] = (
    "np_cho",
    "np_chno",
    "np_cho_light_le348",
    "np_cho_heavy_gt348",
    "enveda_cho",
    "np_both_polarities",
    "np_single_adduct",
)

LIB_MODES: tuple[str, ...] = ("noref", "twins", "nolib")
VALID_TRACKS: tuple[str, ...] = ("track1", "track2", "track3", "infra", "research", "other")
KNOWN_SPEC_KEYS: frozenset[str] = frozenset({
    "name",
    "weight_set",
    "combiner_json",
    "use_fix3_formula",
    "use_frag_v2",
    "loss_weight_floor",
    "ranker_combine",
    "ranker_cols",
    "glacier_col",
    "flare_v1_col",
    "flare_v2_col",
    "iceberg_col",
    "e180_policy",
    "e180_high_gate_cutoff",
    "lib_cutoff",
    "light_lib_cutoff",
    "lib_noref_col",
    "lib_twins_col",
    "e180_rank_penalty",
    "aprior_col",
    "aprior_weight",
    "aprior_keep1",
})


def _default_v31_combiner(filename: str, cube_dir: Path | None = None) -> str:
    alt_v31_name = filename.replace("combiner_v3_v31_", "combiner_v31_", 1)
    cands: list[Path] = []
    if cube_dir is not None:
        cands.append(cube_dir / "combiners" / filename)
        cands.append(cube_dir / "combiners" / alt_v31_name)
    cands.extend([
        ROOT / "pipeline" / "results" / "v31_eval" / alt_v31_name,
        ROOT / "pipeline" / "results" / "v31_eval" / filename,
        ROOT / "pipeline" / "results" / "v3_eval" / filename,
        INPUTS / "combiner_v3" / filename,
        INPUTS / "dev04_cube" / "combiners" / filename,
        INPUTS / "dev04_cube_sources" / "v31_eval" / "final_v31" / filename,
    ])
    for cand in cands:
        if cand.is_file():
            return str(cand)
    # Return canonical non-existent path so `--override combiner_json=...` still works,
    # while un-overridden calls fail loudly in `scv2.load_config` instead of silently substituting v2.
    return str((cube_dir or (INPUTS / "dev04_cube")) / "combiners" / filename)


def needed_channels_for_spec(spec: Mapping[str, Any]) -> list[str]:
    """Return sorted unique channel names referenced by an arrangement spec."""
    chans: set[str] = set()
    refs: list[Any] = list(spec.get("ranker_cols") or [])
    for k in ("glacier_col", "flare_v1_col", "flare_v2_col", "iceberg_col", "aprior_col", "lib_noref_col", "lib_twins_col"):
        if spec.get(k) is not None:
            refs.append(spec[k])
    for ref in refs:
        if isinstance(ref, (list, tuple)) and len(ref) == 2 and str(ref[0]) != "base":
            chans.add(str(ref[0]))
    return sorted(chans)


def preset_arrangement(name: str, *, cube_dir: Path | None = None) -> dict[str, Any]:
    """Return a clean arrangement specification dict for named champion / v3.1 presets."""
    base_s4: dict[str, Any] = {
        "name": "wave_d_s4",
        "weight_set": ENS4_WEIGHT_SET,
        "combiner_json": str(DEFAULT_COMBINER_V2),
        "use_fix3_formula": True,
        "use_frag_v2": True,
        "loss_weight_floor": 0.0,
        "ranker_combine": "zscore_mean",
        "ranker_cols": [
            ["ranker_ens4", "cos_A_ema"],
            ["ranker_ens4", "cos_B_ema"],
            ["ranker_ens4", "cos_sim67"],
            ["ranker_ens4", "cos_final30B"],
        ],
        "glacier_col": ["glacier_v2", "g2_hybrid"],
        "flare_v1_col": ["flare_v1_v2", "flare_v1_score_legacy"],
        "flare_v2_col": ["flare_v1_v2", "flare_v2_score_fe"],
        "iceberg_col": ["iceberg_backfill", "iceberg_hybrid"],
        "e180_policy": "high_gate",
        "e180_high_gate_cutoff": 0.90,
        "lib_cutoff": 0.70,
        "light_lib_cutoff": None,
        "lib_noref_col": None,
        "lib_twins_col": None,
        "e180_rank_penalty": 0.0,
        "aprior_col": None,
        "aprior_weight": 0.0,
        "aprior_keep1": False,
    }
    if name == "wave_d_s4":
        return base_s4
    if name == "wave_d_s4_t1a":
        return {
            **base_s4,
            "name": "wave_d_s4_t1a",
            "lib_cutoff": 0.75,
            "lib_noref_col": ["lib_t1a", "lib_noref_t1a"],
            "lib_twins_col": ["lib_t1a", "lib_twins_t1a"],
        }
    if name == "wave_d":
        return {
            **base_s4,
            "name": "wave_d",
            "use_fix3_formula": False,
            "use_frag_v2": False,
            "loss_weight_floor": None,
            "ranker_combine": "mean",
            "e180_policy": "off",
        }
    if name in ("v31_r6_fl31B_v2_t2q_zref", "v31_r6_fl31B_v2_t2q"):
        return {
            **base_s4,
            "name": name,
            "combiner_json": _default_v31_combiner("combiner_v3_v31_r6_fl31B_v2_t2q_zref.json", cube_dir),
            "ranker_cols": [
                ["ranker_ens4", "cos_A_ema"],
                ["ranker_ens4", "cos_B_ema"],
                ["ranker_ens4", "cos_sim67"],
                ["ranker_ens4", "cos_final30B"],
                ["ranker_v31", "cos_r31A_inst_t2q_fe"],
                ["ranker_v31", "cos_r31B_inst_t2q_fe"],
            ],
            "flare_v1_col": ["flare_v1_v2", "flare_v2_score_fe"],
            "flare_v2_col": ["flare_v31", "flare_fl31B_inst_t2q_score_fe"],
        }
    if name == "v31_ens4_fl31B_v2_t2q_zref":
        return {
            **base_s4,
            "name": name,
            "combiner_json": _default_v31_combiner("combiner_v3_v31_ens4_fl31B_v2_t2q_zref.json", cube_dir),
            "flare_v1_col": ["flare_v1_v2", "flare_v2_score_fe"],
            "flare_v2_col": ["flare_v31", "flare_fl31B_inst_t2q_score_fe"],
        }
    if name == "v31_r6_fl31AB_t2q_zref":
        return {
            **base_s4,
            "name": name,
            "combiner_json": _default_v31_combiner("combiner_v3_v31_r6_fl31AB_t2q_zref.json", cube_dir),
            "ranker_cols": [
                ["ranker_ens4", "cos_A_ema"],
                ["ranker_ens4", "cos_B_ema"],
                ["ranker_ens4", "cos_sim67"],
                ["ranker_ens4", "cos_final30B"],
                ["ranker_v31", "cos_r31A_inst_t2q_fe"],
                ["ranker_v31", "cos_r31B_inst_t2q_fe"],
            ],
            "flare_v1_col": ["flare_v31", "flare_fl31A_inst_t2q_score_fe"],
            "flare_v2_col": ["flare_v31", "flare_fl31B_inst_t2q_score_fe"],
        }
    raise ValueError(
        f"unknown preset {name!r} (valid: wave_d_s4, wave_d_s4_t1a, wave_d, "
        "v31_r6_fl31B_v2_t2q_zref, v31_ens4_fl31B_v2_t2q_zref, v31_r6_fl31AB_t2q_zref)"
    )


def _parse_override_val(raw: str) -> Any:
    low = raw.strip().lower()
    if low in ("null", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(
    spec: dict[str, Any],
    overrides: Sequence[str],
    *,
    allow_hook_keys: bool = False,
) -> dict[str, Any]:
    out = dict(spec)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"empty key in override {item!r}")
        if k not in KNOWN_SPEC_KEYS and not (allow_hook_keys and k.startswith("hook_")):
            hint = " (or prefix custom hook params with 'hook_' when using --hook)" if allow_hook_keys else ""
            raise ValueError(
                f"unknown override key {k!r}{hint}; valid keys: {sorted(KNOWN_SPEC_KEYS)}"
            )
        out[k] = _parse_override_val(v)
    return out


def load_hook(hook_spec: str | None) -> Callable[..., Any] | None:
    if not hook_spec:
        return None
    if ":" not in hook_spec:
        raise ValueError(f"--hook must be 'module.path:function', got {hook_spec!r}")
    mod_name, fn_name = hook_spec.split(":", 1)
    mod = importlib.import_module(mod_name.strip())
    fn = getattr(mod, fn_name.strip())
    if not callable(fn):
        raise TypeError(f"hook {hook_spec!r} is not callable")
    return fn


_VERDICT_LINE_RE = re.compile(
    r"(?:verdict|status|result)[*_`\"']*\s*[:=]\s*[*_`\"']*\b(PASS|BLOCKED|FAIL)\b",
    re.IGNORECASE,
)


def enforce_casmi_guard(datasets: Sequence[str], *, casmi_locked: bool, reviewer_pass_record: Path | None) -> None:
    """Hard CASMI lock: refuse empty/mixed dataset lists or CASMI without --casmi-locked + explicit PASS record."""
    if not datasets:
        raise ValueError("datasets list must not be empty")
    casmi_ds = [str(d) for d in datasets if "casmi" in str(d).lower()]
    non_casmi_ds = [str(d) for d in datasets if "casmi" not in str(d).lower()]
    if not casmi_ds:
        return
    if non_casmi_ds:
        raise ValueError(
            f"STRICT CASMI LOCK: cannot mix CASMI ({casmi_ds}) and dev ({non_casmi_ds}) datasets in one judge.py dirs call"
        )
    if not casmi_locked:
        raise PermissionError(
            "STRICT CASMI LOCK: refusing to score CASMI datasets without --casmi-locked "
            "AND --reviewer-pass-record <path>."
        )
    if reviewer_pass_record is None or not reviewer_pass_record.is_file():
        raise PermissionError(
            f"STRICT CASMI LOCK: --reviewer-pass-record must point to an existing file (got {reviewer_pass_record!r})."
        )
    text = reviewer_pass_record.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise PermissionError(
            f"STRICT CASMI LOCK: --reviewer-pass-record {reviewer_pass_record} is empty/whitespace."
        )
    verdicts = [m.group(1).upper() for m in _VERDICT_LINE_RE.finditer(text)]
    if verdicts:
        if verdicts[-1] != "PASS":
            raise PermissionError(
                f"STRICT CASMI LOCK: --reviewer-pass-record final verdict is {verdicts[-1]!r}, not 'PASS'."
            )
    else:
        if not re.search(r"\bPASS\b", text) or re.search(r"\b(?:BLOCKED|FAIL)\b", text, re.IGNORECASE):
            raise PermissionError(
                f"STRICT CASMI LOCK: --reviewer-pass-record {reviewer_pass_record} must contain an explicit PASS verdict (and no BLOCKED/FAIL verdict)."
            )


def paired_boot(
    a: np.ndarray,
    b: np.ndarray,
    pa_: np.ndarray,
    pb_: np.ndarray,
    *,
    n_boot: int = BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Molecule-by-molecule paired difference + bootstrap 95% CI (exact `ablate_stacked_dev.py` parity)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pa_ = np.asarray(pa_, dtype=np.float64)
    pb_ = np.asarray(pb_, dtype=np.float64)
    n = int(len(a))
    if n == 0:
        return {"n": 0}
    x = b - a
    if np.all(np.abs(x) <= 1e-15) or n_boot <= 0:
        ci = [0.0, 0.0]
    else:
        rng = np.random.default_rng(seed)
        # Chunk bootstrap draws to keep peak RAM tiny even on 3,370 molecules
        means = np.empty(n_boot, dtype=np.float64)
        chunk = 1000
        for s in range(0, n_boot, chunk):
            k = min(chunk, n_boot - s)
            idx = rng.integers(0, n, size=(k, n))
            means[s : s + k] = x[idx].mean(axis=1)
        ci = [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]
    hit_a = np.isfinite(pa_) & (pa_ >= 1) & (pa_ <= CUT)
    hit_b = np.isfinite(pb_) & (pb_ >= 1) & (pb_ <= CUT)
    return {
        "n": n,
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((pa_ == 1).sum()),
        "top1_var": int((pb_ == 1).sum()),
        "hit25_base": round(float(hit_a.mean()), 4),
        "hit25_var": round(float(hit_b.mean()), 4),
    }


def build_slice_masks(molecules: pd.DataFrame, *, tier: str = "dev04") -> dict[str, np.ndarray]:
    """Return the 16 standardized boolean masks (`SLICE_ORDER`) and the report-only masks (`REPORT_ONLY_SLICES`),
    aligned to `molecules`."""
    if tier not in ("fast", "dev04"):
        raise ValueError(f"tier must be 'fast' or 'dev04', got {tier!r}")
    is_dev04 = molecules["fold"].astype(str).to_numpy() != "external_check"
    elig = is_dev04 & molecules["in_fast_canary"].to_numpy(dtype=bool) if tier == "fast" else is_dev04
    ds = molecules["dataset"].astype(str).to_numpy()
    is_np = np.isin(ds, DC.NP_DATASETS)
    is_pub = molecules["pubchem_only"].to_numpy(dtype=bool)
    is_light = molecules["is_light_le348"].to_numpy(dtype=bool)
    mass_fin = np.isfinite(molecules["neutral_mass"].to_numpy(dtype=np.float64))
    is_heavy = mass_fin & (~is_light)
    is_nak = molecules["has_na_k"].to_numpy(dtype=bool)
    is_fcl = molecules["has_formate_cl"].to_numpy(dtype=bool)
    el_class = DC.molecule_element_classes(molecules)
    is_cho = el_class == "CHO"
    is_chno = el_class == "CHNO"
    is_both = molecules["polarity"].astype(str).to_numpy() == "both" if "polarity" in molecules.columns else np.zeros(len(molecules), dtype=bool)
    if "adducts_csv" in molecules.columns:  # the molecule's distinct adducts, joined by commas
        adducts = molecules["adducts_csv"].fillna("").astype(str).to_numpy()
        is_single = np.array([bool(a) and "," not in a for a in adducts], dtype=bool)
    else:
        is_single = np.zeros(len(molecules), dtype=bool)
    return {
        "np_0_4": elig & is_np,
        "enveda_0_4": elig & (ds == "enveda_natural_products"),
        "timsbench": elig & (ds == "timsbench_plant_standards"),
        "public_np_0_4": elig & (ds == "public_natural_products"),
        "gnps_0_4": elig & (ds == "gnps_timstof_stress"),
        "dev_0_4": elig,
        "np_annotated": elig & is_np & (~is_pub),
        "np_pubchem_only": elig & is_np & is_pub,
        "dev_annotated": elig & (~is_pub),
        "dev_pubchem_only": elig & is_pub,
        "np_light_le348": elig & is_np & is_light,
        "np_heavy_gt348": elig & is_np & is_heavy,
        "enveda_light_le348": elig & (ds == "enveda_natural_products") & is_light,
        "enveda_heavy_gt348": elig & (ds == "enveda_natural_products") & is_heavy,
        "np_na_k": elig & is_np & is_nak,
        "np_formate_cl": elig & is_np & is_fcl,
        "np_cho": elig & is_np & is_cho,
        "np_chno": elig & is_np & is_chno,
        "np_cho_light_le348": elig & is_np & is_cho & is_light,
        "np_cho_heavy_gt348": elig & is_np & is_cho & is_heavy,
        "enveda_cho": elig & (ds == "enveda_natural_products") & is_cho,
        "np_both_polarities": elig & is_np & is_both,
        "np_single_adduct": elig & is_np & is_single,
    }


def _eval_mrr_fast(
    mol_arr: np.ndarray,
    n_mol: int,
    scores: np.ndarray,
    formula_rank: np.ndarray,
    is_ans: np.ndarray,
    lib_arr: np.ndarray | None = None,
    cutoff: float | np.ndarray = score.CUTOFF,
) -> tuple[np.ndarray, np.ndarray]:
    perm, _ = score.order(mol_arr, np.nan_to_num(scores, nan=-1e9), formula_rank, lib_arr, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    place = np.full(n_mol, np.nan, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                place[mi] = float(k_idx + 1)
                break
    rr = np.where(np.isfinite(place) & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)
    return place, rr


def _combine_ranker_parts(
    parts: list[np.ndarray],
    mol_arr: np.ndarray,
    n_mol: int,
    mode: str,
    valid_mol_mask: np.ndarray | None = None,
    precomputed_stds: Sequence[float] | None = None,
) -> np.ndarray:
    arrs = [np.asarray(p, dtype=np.float64) for p in parts]
    if len(arrs) == 1:
        return arrs[0].copy()
    if mode in ("mean", "zscore_mean"):
        return scorers.combine_checkpoint_cosines(arrs, mol_arr, mode=mode)
    if mode == "calibrated_mean":
        stds = (
            [float(s) for s in precomputed_stds]
            if precomputed_stds is not None
            else [scv2.mean_within_mol_std(a, mol_arr, n_mol, valid_mol_mask=valid_mol_mask) for a in arrs]
        )
        pos = [s for s in stds if np.isfinite(s) and s > 1e-12]
        ref_std = float(np.median(pos)) if pos else 1.0
        scaled = [a * (ref_std / s if (np.isfinite(s) and s > 1e-12) else 1.0) for a, s in zip(arrs, stds)]
        return scorers.combine_checkpoint_cosines(scaled, mol_arr, mode="mean")
    raise ValueError(f"unsupported ranker_combine mode: {mode!r}")


def _resolve_col(channels: Mapping[str, pd.DataFrame], base: pd.DataFrame, ref: Any) -> np.ndarray:
    if ref is None:
        return np.full(len(base), np.nan, dtype=np.float64)
    if isinstance(ref, str):
        if ref in base.columns:
            return base[ref].to_numpy(np.float64)
        raise KeyError(f"column {ref!r} not in base_candidates")
    if isinstance(ref, (list, tuple)) and len(ref) == 2:
        cname, col = str(ref[0]), str(ref[1])
        if cname == "base":
            return base[col].to_numpy(np.float64)
        if cname not in channels:
            raise KeyError(f"channel {cname!r} not loaded (available: {sorted(channels)})")
        return channels[cname][col].to_numpy(np.float64)
    raise ValueError(f"invalid column reference: {ref!r}")


def _resolve_combiner_path(raw: str | Path, cube_dir: Path | None = None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if cube_dir is not None and (cube_dir / p).is_file():
        return cube_dir / p
    return ROOT / p


def _portable_combiner_ref(raw: str | Path, cube_dir: Path | None = None) -> str:
    """Relativize `combiner_json` against `cube_dir` or `ROOT` so frozen baseline specs remain portable."""
    p = Path(raw).resolve()
    for base_d in ([cube_dir.resolve()] if cube_dir is not None else []) + [ROOT.resolve()]:
        try:
            return str(p.relative_to(base_d))
        except ValueError:
            continue
    return str(raw)


def _extract_ranked_tables(
    sub: pd.DataFrame,
    mol_meta_ds: pd.DataFrame,
    mols: list[str],
    mol_arr: np.ndarray,
    perm: np.ndarray,
    promoted: np.ndarray,
    tot_m: np.ndarray,
    prior: np.ndarray,
    formula_term: np.ndarray,
    frag_term: np.ndarray,
    ana_term: np.ndarray,
    gl: np.ndarray,
    lib_v: np.ndarray | None,
    *,
    keep: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Materialize `ranked/v4`-compatible `(ranked_df, molecules_df)` from an evaluated dataset slice."""
    n_mol = len(mols)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]

    keep_rows: list[np.ndarray] = []
    keep_ranks: list[np.ndarray] = []
    n_cands_map: dict[str, int] = {}
    n_ref_map: dict[str, int] = {}
    n_prom_map: dict[str, int] = {}

    has_ref_arr = sub["has_ref"].to_numpy(dtype=bool) if "has_ref" in sub.columns else np.zeros(len(sub), dtype=bool)
    for mi, mid in enumerate(mols):
        a_i, b_i = int(starts[mi]), int(ends[mi])
        cnt = b_i - a_i
        n_cands_map[mid] = cnt
        if cnt <= 0:
            n_ref_map[mid] = 0
            n_prom_map[mid] = 0
            continue
        grp_perm = perm[a_i:b_i]
        n_ref_map[mid] = int(has_ref_arr[grp_perm].sum())
        n_prom_map[mid] = int(promoted[grp_perm].sum())
        k_take = min(cnt, int(keep))
        keep_rows.append(grp_perm[:k_take])
        keep_ranks.append(np.arange(1, k_take + 1, dtype=np.int32))

    if keep_rows:
        sel = np.concatenate(keep_rows)
        ranks = np.concatenate(keep_ranks)
        lib_sel = np.full(len(sel), np.nan, dtype=np.float64) if lib_v is None else np.asarray(lib_v[sel], dtype=np.float64)
        ranked_df = pd.DataFrame({
            "molecule_id": sub["molecule_id"].iloc[sel].astype(str).to_numpy(),
            "rank": ranks.astype(np.int32),
            "key": sub["key"].iloc[sel].astype(str).to_numpy(),
            "smiles": sub["smiles"].iloc[sel].astype(str).to_numpy() if "smiles" in sub.columns else np.full(len(sel), "", dtype=object),
            "formula_key": sub["formula_key"].iloc[sel].to_numpy(np.uint64) if "formula_key" in sub.columns else np.zeros(len(sel), dtype=np.uint64),
            "formula_rank": sub["formula_rank"].iloc[sel].to_numpy(np.int32),
            "score": np.asarray(tot_m[sel], dtype=np.float64),
            "prior": np.asarray(prior[sel], dtype=np.float64),
            "formula": np.asarray(formula_term[sel], dtype=np.float64),
            "spectral": np.asarray(tot_m[sel] - prior[sel] - formula_term[sel], dtype=np.float64),
            "fragment": np.asarray(frag_term[sel], dtype=np.float64),
            "analogue": np.asarray(ana_term[sel], dtype=np.float64),
            "library_cosine": lib_sel,
            "library_spectra": np.where(np.isfinite(lib_sel), 1, 0).astype(np.int32),
            "promoted": np.asarray(promoted[sel], dtype=bool),
            "source": np.full(len(sel), "index", dtype=object),
            "simulated": np.asarray(gl[sel], dtype=np.float64),
        })
    else:
        ranked_df = pd.DataFrame({
            "molecule_id": pd.Series(dtype="object"),
            "rank": pd.Series(dtype="int32"),
            "key": pd.Series(dtype="object"),
            "smiles": pd.Series(dtype="object"),
            "formula_key": pd.Series(dtype="uint64"),
            "formula_rank": pd.Series(dtype="int32"),
            "score": pd.Series(dtype="float64"),
            "prior": pd.Series(dtype="float64"),
            "formula": pd.Series(dtype="float64"),
            "spectral": pd.Series(dtype="float64"),
            "fragment": pd.Series(dtype="float64"),
            "analogue": pd.Series(dtype="float64"),
            "library_cosine": pd.Series(dtype="float64"),
            "library_spectra": pd.Series(dtype="int32"),
            "promoted": pd.Series(dtype="bool"),
            "source": pd.Series(dtype="object"),
            "simulated": pd.Series(dtype="float64"),
        })

    # Include EVERY molecule in `mol_meta_ds` (including molecules with 0 candidates in base_candidates.parquet)
    all_ds_mids = sorted(mol_meta_ds["molecule_id"].astype(str).unique().tolist())
    n_spec_lookup = (
        dict(zip(mol_meta_ds["molecule_id"].astype(str), mol_meta_ds["n_spectra"].fillna(0).astype(np.int32)))
        if "n_spectra" in mol_meta_ds.columns
        else {}
    )
    mol_rows = []
    for mid in all_ds_mids:
        nc = int(n_cands_map.get(mid, 0))
        mol_rows.append({
            "molecule_id": mid,
            "isomer_status": "ok" if nc > 0 else "no_candidates",
            "status": "ranked" if nc > 0 else "fallback",
            "n_spectra": np.int32(n_spec_lookup.get(mid, 0)),
            "n_candidates": np.int64(nc),
            "n_with_reference": np.int64(n_ref_map.get(mid, 0)),
            "n_promoted": np.int32(n_prom_map.get(mid, 0)),
            "n_guesses": np.int32(min(nc, CUT)),
        })
    if mol_rows:
        molecules_df = pd.DataFrame(mol_rows)
    else:
        molecules_df = pd.DataFrame({
            "molecule_id": pd.Series(dtype="object"),
            "isomer_status": pd.Series(dtype="object"),
            "status": pd.Series(dtype="object"),
            "n_spectra": pd.Series(dtype="int32"),
            "n_candidates": pd.Series(dtype="int64"),
            "n_with_reference": pd.Series(dtype="int64"),
            "n_promoted": pd.Series(dtype="int32"),
            "n_guesses": pd.Series(dtype="int32"),
        })
    return ranked_df, molecules_df


def _evaluate_arrangement_on_cube(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    spec: Mapping[str, Any],
    *,
    tier: str = "dev04",
    modes: Sequence[str] = LIB_MODES,
    hook: Callable[..., Any] | None = None,
    cube_dir: Path | None = None,
    datasets: Sequence[str] | None = None,
    collect_ranked: bool = False,
    keep: int = 100,
) -> tuple[pd.DataFrame, dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]]:
    """Shared scoring & ordering kernel for `score_arrangement_on_cube` and `rank_arrangement_on_cube`."""
    w_ship = combiner.resolve(spec.get("weight_set", ENS4_WEIGHT_SET))
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    loss_floor = spec.get("loss_weight_floor", 0.0)
    l_w = max(float(loss_floor), float(w_ship["l"])) if loss_floor is not None else float(w_ship["l"])
    an_w = float(w_ship["an"])

    cv2_path = _resolve_combiner_path(spec.get("combiner_json", str(DEFAULT_COMBINER_V2)), cube_dir=cube_dir)
    cv2_cfg, _ = scv2.load_config(cv2_path)

    # Resolve full-cube channel vectors once (zero copy where possible)
    rk_col_specs = spec.get("ranker_cols") or [["ranker_ens4", "cos_ens4_zscore_mean"]]
    rk_full_parts = [_resolve_col(channels, base, ref) for ref in rk_col_specs]
    gl_full = _resolve_col(channels, base, spec.get("glacier_col"))
    f1_full = _resolve_col(channels, base, spec.get("flare_v1_col"))
    f2_full = _resolve_col(channels, base, spec.get("flare_v2_col"))
    ic_full = _resolve_col(channels, base, spec.get("iceberg_col"))
    ap_full = _resolve_col(channels, base, spec.get("aprior_col")) if spec.get("aprior_col") else None
    lib_noref_full = _resolve_col(channels, base, spec.get("lib_noref_col")) if spec.get("lib_noref_col") else None
    lib_twins_full = _resolve_col(channels, base, spec.get("lib_twins_col")) if spec.get("lib_twins_col") else None
    ap_w = float(spec.get("aprior_weight", 0.0) or 0.0)

    use_f3 = bool(spec.get("use_fix3_formula", True))
    use_fv2 = bool(spec.get("use_frag_v2", True))
    rk_mode = str(spec.get("ranker_combine", "zscore_mean"))
    e180_policy = str(spec.get("e180_policy", "high_gate"))
    lib_cut_default = float(spec.get("lib_cutoff", 0.70))
    e180_hg_cut = float(spec.get("e180_high_gate_cutoff", 0.90))
    light_lib_cut = spec.get("light_lib_cutoff", None)
    e180_rank_pen = float(spec.get("e180_rank_penalty", 0.0) or 0.0)

    if tier == "fast":
        active_mids = set(molecules.loc[molecules["in_fast_canary"].to_numpy(bool), "molecule_id"].astype(str))
    else:
        active_mids = set(molecules["molecule_id"].astype(str))

    mol_meta_by_id = molecules.set_index(molecules["molecule_id"].astype(str))
    results: dict[str, dict[str, float]] = {f"{k}_{m}": {} for m in modes for k in ("place", "rr")}
    ranked_tables: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    target_datasets = tuple(DC.DEV_DATASETS) if datasets is None else tuple(datasets)
    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in target_datasets:
        ds_idx_full = np.flatnonzero(ds_col == ds)
        if len(ds_idx_full) == 0:
            continue
        # Precompute full-dev04 calibrated_mean stds before slicing to `tier == "fast"` so fast matches dev04 exactly
        cal_stds: list[float] | None = None
        if rk_mode == "calibrated_mean" and len(rk_full_parts) > 1:
            sub_full = base.iloc[ds_idx_full]
            mols_full = sorted(sub_full["molecule_id"].astype(str).unique().tolist())
            mp_full = {m: i for i, m in enumerate(mols_full)}
            mol_arr_full = sub_full["molecule_id"].astype(str).map(mp_full).to_numpy(np.int64)
            valid_full = np.array([str(mol_meta_by_id.at[m, "fold"]) != "external_check" for m in mols_full], dtype=bool)
            cal_stds = [
                scv2.mean_within_mol_std(p[ds_idx_full], mol_arr_full, len(mols_full), valid_mol_mask=valid_full)
                for p in rk_full_parts
            ]

        ds_idx = ds_idx_full
        sub = base.iloc[ds_idx]
        if tier == "fast":
            keep_local = sub["molecule_id"].astype(str).isin(active_mids).to_numpy()
            ds_idx = ds_idx[keep_local]
            if len(ds_idx) == 0:
                continue
            sub = base.iloc[ds_idx]

        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3" if use_f3 else "formula_llr_legacy"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2" if use_fv2 else "raw_frag_water"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2" if use_fv2 else "raw_loss"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)

        ds_parts = [p[ds_idx] for p in rk_full_parts]
        valid_mol_mask = np.array([str(mol_meta_by_id.at[m, "fold"]) != "external_check" for m in mols], dtype=bool)
        rk = _combine_ranker_parts(
            ds_parts, mol_arr, n_mol, rk_mode,
            valid_mol_mask=valid_mol_mask,
            precomputed_stds=cal_stds,
        )
        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]

        regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        has_fla_ch = "frag_loss_ana" in cv2_cfg["channels"]
        base_anchor = (
            b_w * np.nan_to_num(rk[short], nan=0.0)
            + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
            + (fla[short] if has_fla_ch else 0.0)
        )
        chan_dict: dict[str, np.ndarray] = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
        }
        if has_fla_ch:
            chan_dict["frag_loss_ana"] = fla[short]
        ap_sl = np.nan_to_num(ap_full[ds_idx][short], nan=0.0) if (ap_full is not None and ap_w != 0.0) else None
        keep1_ap = bool(spec.get("aprior_keep1", False))
        # Route aprior directly through scv2.apply_combiner (fusion.py parity) unless aprior_keep1 needs pre-aprior leader
        new_sp, _ = scv2.apply_combiner(
            cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes,
            aprior_short=(ap_sl if (ap_sl is not None and not keep1_ap) else None),
            aprior_weight_override=(ap_w if (ap_sl is not None and not keep1_ap) else (0.0 if (ap_sl is not None and keep1_ap) else None)),
        )
        sp_sl = new_sp if has_fla_ch else (fla[short] + new_sp)
        tot_base = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot_base[short] = prior[short] + a_w * fllr[short] + sp_sl
        if ap_sl is not None and keep1_ap:
            # Vectorized O(N log N) pre-aprior rank-1 preservation (NaN-safe, breaking ties by formula_rank ascending)
            safe_pre = np.nan_to_num(tot_base, nan=-1e9)
            order_m = np.argsort(mol_arr, kind="mergesort")
            sorted_m = mol_arr[order_m]
            starts_m = np.searchsorted(sorted_m, np.arange(n_mol))
            ends_m = np.r_[starts_m[1:], len(order_m)]
            tot_after = tot_base.copy()
            tot_after[short] = tot_after[short] + ap_w * ap_sl
            safe_after = np.nan_to_num(tot_after, nan=-1e9)
            for mi in range(n_mol):
                a_i, b_i = int(starts_m[mi]), int(ends_m[mi])
                if b_i - a_i <= 1:
                    continue
                grp_rows = order_m[a_i:b_i]
                pre_best_local = int(np.lexsort((frank[grp_rows], -safe_pre[grp_rows]))[0])
                tr = int(grp_rows[pre_best_local])
                grp_after = safe_after[grp_rows]
                max_other = float(np.max(np.delete(grp_after, pre_best_local)))
                if max_other >= float(safe_after[tr]):
                    tot_after[tr] = max_other + 1e-6
            tot_base = tot_after
        if e180_rank_pen != 0.0:
            tot_base = tot_base - np.where(e180_mask, e180_rank_pen, 0.0)

        mol_is_light = np.array([bool(mol_meta_by_id.at[m, "is_light_le348"]) for m in mols], dtype=bool)
        row_is_light = mol_is_light[mol_arr]

        mol_meta_ds = molecules[molecules["dataset"].astype(str) == ds]
        if tier == "fast":
            mol_meta_ds = mol_meta_ds[mol_meta_ds["molecule_id"].astype(str).isin(active_mids)]
        formula_term = a_w * fllr
        frag_term = f_w * frag + l_w * loss
        ana_term = an_w * ana

        for mode in modes:
            if mode == "nolib":
                lib_v = None
                cut_v: float | np.ndarray = lib_cut_default
            elif mode in ("noref", "twins"):
                lib_override_full = lib_noref_full if mode == "noref" else lib_twins_full
                if e180_policy == "off":
                    lib_v = (
                        lib_override_full[ds_idx].astype(np.float64, copy=False)
                        if lib_override_full is not None
                        else sub[f"lib_{mode}_off"].to_numpy(np.float64)
                    )
                    cut_v = np.full(len(sub), lib_cut_default, dtype=np.float64)
                elif e180_policy == "exclude":
                    raw_lib = (
                        lib_override_full[ds_idx].astype(np.float64, copy=False)
                        if lib_override_full is not None
                        else sub[f"lib_{mode}_off"].to_numpy(np.float64)
                    )
                    lib_v = np.where(e180_mask, np.nan, raw_lib)
                    cut_v = np.full(len(sub), lib_cut_default, dtype=np.float64)
                elif e180_policy == "high_gate":
                    lib_v = (
                        lib_override_full[ds_idx].astype(np.float64, copy=False)
                        if lib_override_full is not None
                        else sub[f"lib_{mode}_hg"].to_numpy(np.float64)
                    )
                    cut_v = np.where(e180_mask, max(e180_hg_cut, lib_cut_default), lib_cut_default).astype(np.float64)
                else:
                    raise ValueError(f"unsupported e180_policy: {e180_policy!r}")
                if light_lib_cut is not None:
                    lc_f = float(light_lib_cut)
                    if e180_policy == "high_gate":
                        light_target = np.where(e180_mask, np.maximum(cut_v, lc_f), lc_f)
                    else:
                        light_target = lc_f
                    cut_v = np.where(row_is_light, light_target, cut_v)
            else:
                raise ValueError(f"unsupported mode: {mode!r}")

            tot_m = tot_base
            if hook is not None:
                tot_m, lib_v, cut_v = hook(
                    ds,
                    {
                        "mode": mode,
                        "mols": mols,
                        "mol_arr": mol_arr,
                        "short": short,
                        "tot": tot_base.copy(),
                        "lib_sim": None if lib_v is None else lib_v.copy(),
                        "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                        "candidates": sub,
                        "molecules": mol_meta_by_id.loc[mols].reset_index(drop=True),
                        "spec": spec,
                    },
                )
            perm, promoted = score.order(mol_arr, np.nan_to_num(tot_m, nan=-1e9), frank, lib_v, cut_v)
            pm_arr = mol_arr[perm]
            starts_p = np.searchsorted(pm_arr, np.arange(n_mol))
            ends_p = np.r_[starts_p[1:], len(perm)]
            pl = np.full(n_mol, np.nan, dtype=np.float64)
            for mi in range(n_mol):
                a_p, b_p = int(starts_p[mi]), int(ends_p[mi])
                for k_idx, r in enumerate(perm[a_p : min(b_p, a_p + CUT)]):
                    if is_ans[r]:
                        pl[mi] = float(k_idx + 1)
                        break
            rr = np.where(np.isfinite(pl) & (pl <= CUT), 1.0 / np.where(np.isfinite(pl), pl, 1.0), 0.0)
            p_dst = results[f"place_{mode}"]
            r_dst = results[f"rr_{mode}"]
            for mi, mid in enumerate(mols):
                p_dst[mid] = float(pl[mi])
                r_dst[mid] = float(rr[mi])
            if collect_ranked:
                ranked_tables[(ds, mode)] = _extract_ranked_tables(
                    sub,
                    mol_meta_ds,
                    mols,
                    mol_arr,
                    perm,
                    promoted,
                    tot_m,
                    prior,
                    formula_term,
                    frag_term,
                    ana_term,
                    gl,
                    lib_v,
                    keep=keep,
                )

    mids_all = molecules["molecule_id"].astype(str).tolist()
    out = pd.DataFrame({"molecule_id": mids_all})
    for mode in modes:
        p_map = results[f"place_{mode}"]
        r_map = results[f"rr_{mode}"]
        out[f"place_{mode}"] = [p_map.get(m, np.nan) for m in mids_all]
        out[f"rr_{mode}"] = [r_map.get(m, np.nan) for m in mids_all]
    return out, ranked_tables


def score_arrangement_on_cube(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    spec: Mapping[str, Any],
    *,
    tier: str = "dev04",
    modes: Sequence[str] = LIB_MODES,
    hook: Callable[..., Any] | None = None,
    cube_dir: Path | None = None,
) -> pd.DataFrame:
    """Score an arrangement spec on the dev04 cube across requested library modes.

    Returns a DataFrame indexed by `molecule_id` (matching `molecules["molecule_id"]`) with
    columns `place_<mode>` and `rr_<mode>` for each mode in `modes`.
    """
    out, _ = _evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier=tier,
        modes=modes,
        hook=hook,
        cube_dir=cube_dir,
        collect_ranked=False,
    )
    return out


def rank_arrangement_on_cube(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    spec: Mapping[str, Any],
    *,
    tier: str = "dev04",
    modes: Sequence[str] = LIB_MODES,
    hook: Callable[..., Any] | None = None,
    cube_dir: Path | None = None,
    datasets: Sequence[str] | None = None,
    keep: int = 100,
) -> tuple[pd.DataFrame, dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]]:
    """Score and materialize `ranked/v4`-compatible `(ranked_df, molecules_df)` tables per `(dataset, mode)`.

    Shares the exact scoring and `score.order` kernel of `score_arrangement_on_cube` for bit-for-bit parity.
    """
    return _evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier=tier,
        modes=modes,
        hook=hook,
        cube_dir=cube_dir,
        datasets=datasets,
        collect_ranked=True,
        keep=keep,
    )


def compare_per_molecule(
    molecules: pd.DataFrame,
    base_pm: pd.DataFrame,
    var_pm: pd.DataFrame,
    *,
    tier: str = "dev04",
    modes: Sequence[str] = LIB_MODES,
    n_boot: int = BOOT,
) -> dict[str, dict[str, Any]]:
    """Compute paired deltas + bootstrap 95% CIs across the 16 mandatory slices and the report-only slices for each
    library mode."""
    masks = build_slice_masks(molecules, tier=tier)
    mids = molecules["molecule_id"].astype(str).tolist()
    b_idx = base_pm.set_index(base_pm["molecule_id"].astype(str)).reindex(mids)
    v_idx = var_pm.set_index(var_pm["molecule_id"].astype(str)).reindex(mids)

    report: dict[str, dict[str, Any]] = {}
    for mode in modes:
        ra = np.nan_to_num(b_idx[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rb = np.nan_to_num(v_idx[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        pa_ = b_idx[f"place_{mode}"].to_numpy(np.float64)
        pb_ = v_idx[f"place_{mode}"].to_numpy(np.float64)
        mode_rep: dict[str, Any] = {}
        for sname in (*SLICE_ORDER, *REPORT_ONLY_SLICES):
            m = masks[sname]
            mode_rep[sname] = paired_boot(ra[m], rb[m], pa_[m], pb_[m], n_boot=n_boot)
        report[mode] = mode_rep
    return report


def decide_verdict(
    report: Mapping[str, Mapping[str, Any]],
    *,
    tier: str = "dev04",
    require_twins: bool = True,
) -> tuple[str, list[str]]:
    """Deterministic `KEEP / DROP / INCONCLUSIVE` gate (zero self-grading!).

    Uses both statistical significance (95% bootstrap CI) and tier-aware hard magnitude floors so
    genuine regressions are rejected immediately while small-N sampling jitter (especially on
    `--tier fast` where Enveda is 54% of `np_0_4`) does not falsely DROP a valid model.
    """
    reasons: list[str] = []
    noref = report.get("noref")
    if not noref or noref.get("np_0_4", {}).get("n", 0) == 0:
        return "INCONCLUSIVE", ["missing noref np_0_4 slice"]

    np_r = noref["np_0_4"]
    env_r = noref.get("enveda_0_4", {})
    pub_r = noref.get("dev_pubchem_only", {})
    dev_r = noref.get("dev_0_4", {})
    tw_np = report.get("twins", {}).get("np_0_4", {})
    has_twins = tw_np.get("n", 0) > 0

    def _sig_drop(r: Mapping[str, Any], tol: float, hard_floor: float) -> bool:
        if r.get("n", 0) == 0:
            return False
        diff = float(r["diff"])
        ci_hi = float(r["ci95"][1])
        return diff < hard_floor or (diff < tol and ci_hi < 0.0)

    is_fast = tier == "fast"
    np_floor = -0.015 if is_fast else -0.002
    sub_floor = -0.025 if is_fast else -0.015
    tw_floor = -0.010 if is_fast else -0.005

    drop_reasons: list[str] = []
    if _sig_drop(np_r, tol=-0.0005, hard_floor=np_floor):
        drop_reasons.append(f"NP04 noref regressed ({np_r['diff']:+.4f}, CI [{np_r['ci95'][0]:+.4f}, {np_r['ci95'][1]:+.4f}])")
    if _sig_drop(env_r, tol=-0.005, hard_floor=sub_floor):
        drop_reasons.append(f"Enveda noref regressed ({env_r['diff']:+.4f}, CI [{env_r['ci95'][0]:+.4f}, {env_r['ci95'][1]:+.4f}])")
    if _sig_drop(pub_r, tol=-0.005, hard_floor=sub_floor):
        drop_reasons.append(f"PubChem-only noref regressed ({pub_r['diff']:+.4f}, CI [{pub_r['ci95'][0]:+.4f}, {pub_r['ci95'][1]:+.4f}])")
    if _sig_drop(tw_np, tol=-0.003, hard_floor=tw_floor):
        drop_reasons.append(f"NP04 twins regressed ({tw_np['diff']:+.4f}, CI [{tw_np['ci95'][0]:+.4f}, {tw_np['ci95'][1]:+.4f}])")
    if drop_reasons:
        return "DROP", drop_reasons

    ci_lo = float(np_r["ci95"][0])
    would_keep = False
    if ci_lo > 0.0:
        reasons.append(f"NP04 noref {np_r['diff']:+.4f} with 95% CI [{ci_lo:+.4f}, {np_r['ci95'][1]:+.4f}] > 0 and all guards pass")
        would_keep = True
    elif np_r["diff"] >= 0.002 and env_r.get("diff", 0.0) >= 0.0 and dev_r.get("diff", 0.0) >= 0.001:
        reasons.append(f"NP04 noref {np_r['diff']:+.4f}, Enveda {env_r.get('diff', 0.0):+.4f}, Dev04 {dev_r.get('diff', 0.0):+.4f}, all guards pass")
        would_keep = True

    if would_keep:
        if require_twins and not has_twins:
            reasons.append("capped at INCONCLUSIVE: twins mode was not evaluated")
            return "INCONCLUSIVE", reasons
        return "KEEP", reasons

    msg = f"NP04 noref {np_r['diff']:+.4f} CI [{ci_lo:+.4f}, {np_r['ci95'][1]:+.4f}] within noise (guards passed)"
    if not has_twins:
        msg += "; twins not evaluated"
    reasons.append(msg)
    return "INCONCLUSIVE", reasons


def ci_positive_bundling_diagnostic(
    report: Mapping[str, Mapping[str, Any]],
    *,
    combined_stack: bool = False,
) -> dict[str, Any]:
    """4 Dec 2026 CI-Positive Bundling diagnostic block for `cube` and `dirs` JSON records.

    Checks whether `np_0_4` or `np_cho` (noref) has 95% CI strictly > 0 (or strictly zero-loss
    with positive `enveda_0_4`), and whether real-`timsTOF` slices (`enveda_0_4`, `timsbench`)
    are non-regressing (`diff >= -0.0015` with 95% CI covering 0 per component, or `>= 0.0000`
    on a combined stack).
    """
    nr = report.get("noref", {})
    np_r = nr.get("np_0_4", {})
    cho_r = nr.get("np_cho", {})
    env_r = nr.get("enveda_0_4", {})
    tb_r = nr.get("timsbench", {})
    dev_r = nr.get("dev_0_4", {})

    def _ci_pos(rec: Mapping[str, Any]) -> bool:
        return rec.get("n", 0) > 0 and float(rec.get("ci95", [0.0, 0.0])[0]) > 0.0

    def _timstof_ok(rec: Mapping[str, Any]) -> bool:
        if rec.get("n", 0) == 0:
            return True
        diff = float(rec.get("diff", 0.0))
        ci_hi = float(rec.get("ci95", [0.0, 0.0])[1])
        if combined_stack:
            return diff >= 0.0
        return diff >= -0.0015 and ci_hi >= 0.0

    np_ci_pos = _ci_pos(np_r)
    cho_ci_pos = _ci_pos(cho_r)
    zero_loss_env_pos = bool(
        np_r.get("n", 0) > 0
        and int(np_r.get("worse", 0)) == 0
        and int(dev_r.get("worse", 0)) == 0
        and env_r.get("n", 0) > 0
        and float(env_r.get("diff", 0.0)) > 0.0
    )
    env_ok = _timstof_ok(env_r)
    tb_ok = _timstof_ok(tb_r)
    timstof_ok = env_ok and tb_ok

    return {
        "combined_stack": bool(combined_stack),
        "np_0_4_ci_positive": np_ci_pos,
        "np_cho_ci_positive": cho_ci_pos,
        "zero_loss_enveda_positive": zero_loss_env_pos,
        "enveda_non_regressing": env_ok,
        "timsbench_non_regressing": tb_ok,
        "real_timstof_non_regressing": timstof_ok,
        "eligible_for_bundling": bool((np_ci_pos or cho_ci_pos or zero_loss_env_pos) and timstof_ok),
        "slices": {
            "np_0_4": {"n": np_r.get("n", 0), "diff": np_r.get("diff"), "ci95": np_r.get("ci95")},
            "np_cho": {"n": cho_r.get("n", 0), "diff": cho_r.get("diff"), "ci95": cho_r.get("ci95")},
            "enveda_0_4": {"n": env_r.get("n", 0), "diff": env_r.get("diff"), "ci95": env_r.get("ci95")},
            "timsbench": {"n": tb_r.get("n", 0), "diff": tb_r.get("diff"), "ci95": tb_r.get("ci95")},
        },
    }


def _timsbench_sanity_note(
    n_tb: int,
    tb_delta: float | None,
    *,
    tb_worse: int | None = None,
    tb_better: int | None = None,
) -> dict[str, Any]:
    """Treat small `timsbench` (n=17) flips as a severe-regression sanity check rather than a 1-molecule veto."""
    if n_tb <= 0 or tb_delta is None:
        return {
            "n": 0,
            "delta": None,
            "severe_regression_floor": TIMSBENCH_SEVERE_REGRESSION_FLOOR,
            "severe_regression": False,
            "status": "not_evaluated",
            "note": "timsbench not present in evaluated slice.",
        }
    delta_f = float(tb_delta)
    severe = bool(delta_f < TIMSBENCH_SEVERE_REGRESSION_FLOOR)
    counts_txt = (
        f" (better={tb_better}, worse={tb_worse})"
        if (tb_better is not None and tb_worse is not None)
        else ""
    )
    if severe:
        status = "severe_regression"
        note = (
            f"timsbench (n={n_tb}) delta={delta_f:+.4f}{counts_txt} is below severe-regression "
            f"sanity floor ({TIMSBENCH_SEVERE_REGRESSION_FLOOR:+.3f}); investigate real-timsTOF regression."
        )
    elif delta_f < 0.0:
        status = "minor_jitter_ok"
        note = (
            f"timsbench (n={n_tb}) delta={delta_f:+.4f}{counts_txt} is above severe-regression "
            f"sanity floor ({TIMSBENCH_SEVERE_REGRESSION_FLOOR:+.3f}); treat small n=17 flips as sanity check, "
            "not single-molecule veto, for non-neural changes; neural models still forbid any timsbench drop per AGENTS.md."
        )
    else:
        status = "ok"
        note = f"timsbench (n={n_tb}) non-regressing (delta={delta_f:+.4f}{counts_txt})."
    return {
        "n": int(n_tb),
        "delta": round(delta_f, 4),
        "severe_regression_floor": TIMSBENCH_SEVERE_REGRESSION_FLOOR,
        "severe_regression": severe,
        "status": status,
        "note": note,
    }


def expected_board_mrr_summary(
    report: Mapping[str, Mapping[str, Any]],
    *,
    mode: str = "noref",
    lao_slices: Mapping[str, Mapping[str, Any]] | None = None,
    use_incremental_lao: bool = False,
) -> dict[str, Any]:
    """Additive `expected_board_mrr` summary block for `judge.py` (`cube`, `dirs`, and `lao`).

    Reports the `enveda_0_4 + timsbench` real-timsTOF joint expected MRR alongside a `timsbench`
    severe-regression sanity note, without altering any existing `decide_verdict` or `evaluate_lao`
    verdict logic:
      - When `lao_slices` is provided (Condition A + Condition B both present): computes
        `0.635 * ΔCondA + 0.365 * ΔCondB` (matching M6/Sub #1 63.5% in-DB / 36.5% Class 3 split)
        on the N-weighted `enveda_0_4 + timsbench` pool and per slice.
      - Otherwise (`cube` / `dirs`, Condition A only): computes the N-weighted `enveda_0_4 + timsbench`
        joint MRR delta and its in-DB-only expected board contribution (`0.635 * ΔCondA`).
    """
    if lao_slices is not None:
        env_s = lao_slices.get("enveda_0_4", {})
        tb_s = lao_slices.get("timsbench", {})
        n_env = int(env_s.get("n", 0) or 0)
        n_tb = int(tb_s.get("n", 0) or 0)
        n_joint = n_env + n_tb
        key_a = "delta_H_mrr25" if use_incremental_lao else "H_mrr25"
        key_b = "delta_G_mrr25" if use_incremental_lao else "G_mrr25"

        def _slice_lao_joint(srec: Mapping[str, Any]) -> dict[str, Any]:
            n_s = int(srec.get("n", 0) or 0)
            if n_s <= 0:
                return {"n": 0, "delta_cond_a": None, "delta_cond_b": None, "expected_board_delta": None}
            da = float(srec.get(key_a, 0.0) or 0.0)
            db = float(srec.get(key_b, 0.0) or 0.0)
            eb = BOARD_IN_DB_WEIGHT * da + BOARD_MISSING_DB_WEIGHT * db
            return {
                "n": n_s,
                "delta_cond_a": round(da, 4),
                "delta_cond_b": round(db, 4),
                "expected_board_delta": round(eb, 4),
            }

        env_out = _slice_lao_joint(env_s)
        tb_out = _slice_lao_joint(tb_s)
        if n_joint > 0:
            da_j = (
                (n_env * float(env_s.get(key_a, 0.0) or 0.0) + n_tb * float(tb_s.get(key_a, 0.0) or 0.0))
                / float(n_joint)
            )
            db_j = (
                (n_env * float(env_s.get(key_b, 0.0) or 0.0) + n_tb * float(tb_s.get(key_b, 0.0) or 0.0))
                / float(n_joint)
            )
            eb_j = BOARD_IN_DB_WEIGHT * da_j + BOARD_MISSING_DB_WEIGHT * db_j
        else:
            da_j = db_j = eb_j = None

        return {
            "schema_version": "expected_board_mrr_judge/v1",
            "mode": mode,
            "has_cond_b": True,
            "incremental_lao": bool(use_incremental_lao),
            "weights": {"in_db_cond_a": BOARD_IN_DB_WEIGHT, "missing_db_cond_b": BOARD_MISSING_DB_WEIGHT},
            "formula": "0.635 * delta_cond_a + 0.365 * delta_cond_b",
            "n_joint": n_joint,
            "delta_cond_a": round(da_j, 4) if da_j is not None else None,
            "delta_cond_b": round(db_j, 4) if db_j is not None else None,
            "joint_expected_board_delta": round(eb_j, 4) if eb_j is not None else None,
            "slices": {"enveda_0_4": env_out, "timsbench": tb_out},
            "timsbench_sanity": _timsbench_sanity_note(n_tb, tb_out["expected_board_delta"]),
        }

    mrep = report.get(mode, {})
    env_r = mrep.get("enveda_0_4", {})
    tb_r = mrep.get("timsbench", {})
    n_env = int(env_r.get("n", 0) or 0)
    n_tb = int(tb_r.get("n", 0) or 0)
    n_joint = n_env + n_tb

    if n_joint > 0:
        env_base = float(env_r.get("base", 0.0) or 0.0)
        env_var = float(env_r.get("variant", 0.0) or 0.0)
        env_diff = float(env_r.get("diff", 0.0) or 0.0)
        tb_base = float(tb_r.get("base", 0.0) or 0.0)
        tb_var = float(tb_r.get("variant", 0.0) or 0.0)
        tb_diff = float(tb_r.get("diff", 0.0) or 0.0)
        joint_base = (n_env * env_base + n_tb * tb_base) / float(n_joint)
        joint_var = (n_env * env_var + n_tb * tb_var) / float(n_joint)
        joint_diff = (n_env * env_diff + n_tb * tb_diff) / float(n_joint)
        in_db_board_delta = BOARD_IN_DB_WEIGHT * joint_diff
    else:
        joint_base = joint_var = joint_diff = in_db_board_delta = None

    return {
        "schema_version": "expected_board_mrr_judge/v1",
        "mode": mode,
        "has_cond_b": False,
        "weights": {"in_db_cond_a": BOARD_IN_DB_WEIGHT, "missing_db_cond_b": BOARD_MISSING_DB_WEIGHT},
        "formula": "N-weighted enveda_0_4 + timsbench joint MRR (in_db_board_delta = 0.635 * joint_diff assuming delta_cond_b = 0)",
        "n_joint": n_joint,
        "joint_base_mrr": round(joint_base, 4) if joint_base is not None else None,
        "joint_variant_mrr": round(joint_var, 4) if joint_var is not None else None,
        "joint_diff": round(joint_diff, 4) if joint_diff is not None else None,
        "delta_cond_a": round(joint_diff, 4) if joint_diff is not None else None,
        "delta_cond_b": None,
        "joint_expected_board_delta": round(in_db_board_delta, 4) if in_db_board_delta is not None else None,
        "slices": {
            "enveda_0_4": {
                "n": n_env,
                "base": env_r.get("base") if n_env > 0 else None,
                "variant": env_r.get("variant") if n_env > 0 else None,
                "diff": env_r.get("diff") if n_env > 0 else None,
                "ci95": env_r.get("ci95") if n_env > 0 else None,
            },
            "timsbench": {
                "n": n_tb,
                "base": tb_r.get("base") if n_tb > 0 else None,
                "variant": tb_r.get("variant") if n_tb > 0 else None,
                "diff": tb_r.get("diff") if n_tb > 0 else None,
                "ci95": tb_r.get("ci95") if n_tb > 0 else None,
            },
        },
        "timsbench_sanity": _timsbench_sanity_note(
            n_tb,
            float(tb_r.get("diff", 0.0)) if n_tb > 0 else None,
            tb_worse=int(tb_r.get("worse", 0)) if n_tb > 0 and "worse" in tb_r else None,
            tb_better=int(tb_r.get("better", 0)) if n_tb > 0 and "better" in tb_r else None,
        ),
    }


def _boot_ci95(vec: np.ndarray, n_boot: int = BOOT) -> list[float]:
    n = len(vec)
    if n == 0 or np.all(np.abs(vec) <= 1e-15) or n_boot <= 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s : s + k] = vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def evaluate_lao(
    molecules: pd.DataFrame,
    base_A: pd.DataFrame,
    var_A: pd.DataFrame,
    var_B: pd.DataFrame,
    *,
    base_reach_A: pd.DataFrame | None = None,
    base_reach_B: pd.DataFrame | None = None,
    tier: str = "dev04",
    mode: str = "noref",
    verdict_mode: str = "legacy",
    cond_c_recall_gain: float | None = None,
    combined_stack: bool = False,
    n_boot: int = BOOT,
) -> dict[str, Any]:
    """Track 2 Leave-Answer-Out gate: Condition A Harm `H`, Condition B Gain `G`, and `Net(p) = (1-p)*H + p*G`.

    Supports two verdict modes:
      - `legacy` (default): original zero-harm gate (`dev_0_4 H_top1 >= 0`, `mean_gen <= 2.0`, `ann Net@25% > 0.005`).
      - `incremental` (4 Dec 2026 ruling): paired bootstrap against current Reach baseline (`base_reach_A`/`base_reach_B`
        if provided, else zero-Reach baseline) requiring `np_annotated ΔNet@25%` 95% CI > 0 (or zero-loss + positive
        `enveda_0_4` / Cond-C recall), `enveda_0_4 H_top1 >= 0.0000`, `np_annotated H_top1 >= -0.0015`,
        `dev_pubchem_only H_mrr25 >= -0.005`, `dev_pubchem_only ΔNet@25% >= -0.0005`, `mean_gen_in_top25 <= 3.5`,
        and real-`timsTOF` non-regression (`enveda_0_4`, `timsbench`).
    """
    if verdict_mode not in ("legacy", "incremental"):
        raise ValueError(f"verdict_mode must be 'legacy' or 'incremental', got {verdict_mode!r}")

    masks = build_slice_masks(molecules, tier=tier)
    mids = molecules["molecule_id"].astype(str).tolist()
    bA = base_A.set_index(base_A["molecule_id"].astype(str)).reindex(mids)
    vA = var_A.set_index(var_A["molecule_id"].astype(str)).reindex(mids)
    vB = var_B.set_index(var_B["molecule_id"].astype(str)).reindex(mids)

    rr_bA = np.nan_to_num(bA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
    rr_vA = np.nan_to_num(vA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
    rr_vB = np.nan_to_num(vB[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
    pl_bA = bA[f"place_{mode}"].to_numpy(np.float64)
    pl_vA = vA[f"place_{mode}"].to_numpy(np.float64)
    pl_vB = vB[f"place_{mode}"].to_numpy(np.float64)
    n_gen_A = (
        np.nan_to_num(vA["n_gen_in_top25"].to_numpy(np.float64), nan=0.0)
        if "n_gen_in_top25" in vA.columns
        else np.zeros(len(mids), dtype=np.float64)
    )

    has_reach_base = base_reach_A is not None or base_reach_B is not None
    if has_reach_base:
        if base_reach_A is not None:
            brA = base_reach_A.set_index(base_reach_A["molecule_id"].astype(str)).reindex(mids)
            rr_brA = np.nan_to_num(brA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        else:
            rr_brA = rr_bA
        if base_reach_B is not None:
            brB = base_reach_B.set_index(base_reach_B["molecule_id"].astype(str)).reindex(mids)
            rr_brB = np.nan_to_num(brB[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        else:
            rr_brB = np.zeros(len(mids), dtype=np.float64)
    else:
        rr_brA = rr_bA
        rr_brB = np.zeros(len(mids), dtype=np.float64)

    slices_out: dict[str, Any] = {}
    for sname in (
        "np_0_4",
        "enveda_0_4",
        "timsbench",
        "np_annotated",
        "np_pubchem_only",
        "dev_0_4",
        "dev_annotated",
        "dev_pubchem_only",
        "np_light_le348",
        "np_heavy_gt348",
    ):
        m = masks[sname]
        n = int(m.sum())
        if n == 0:
            slices_out[sname] = {"n": 0}
            continue
        h_vec = rr_vA[m] - rr_bA[m]  # <= 0 is harm
        g_vec = rr_vB[m]              # >= 0 is recovery when answer deleted
        h_br = rr_brA[m] - rr_bA[m]
        g_br = rr_brB[m]
        h_top1 = float(((pl_vA[m] == 1).mean()) - ((pl_bA[m] == 1).mean()))
        hit25_B = float((np.isfinite(pl_vB[m]) & (pl_vB[m] <= CUT)).mean())
        rec: dict[str, Any] = {
            "n": n,
            "H_mrr25": round(float(h_vec.mean()), 4),
            "H_top1": round(h_top1, 4),
            "G_mrr25": round(float(g_vec.mean()), 4),
            "G_hit25": round(hit25_B, 4),
            "mean_gen_in_top25": round(float(np.nanmean(n_gen_A[m])), 3),
        }
        for p_lbl, p_val in (("net_p25", 0.25), ("net_p35", 0.35)):
            net_vec = (1.0 - p_val) * h_vec + p_val * g_vec
            rec[p_lbl] = round(float(net_vec.mean()), 4)
            rec[f"{p_lbl}_ci95"] = _boot_ci95(net_vec, n_boot=n_boot)

            base_net_vec = (1.0 - p_val) * h_br + p_val * g_br
            d_net_vec = net_vec - base_net_vec
            rec[f"delta_{p_lbl}"] = round(float(d_net_vec.mean()), 4)
            rec[f"delta_{p_lbl}_ci95"] = _boot_ci95(d_net_vec, n_boot=n_boot)
            if p_lbl == "net_p25":
                rec["delta_net_p25_better"] = int((d_net_vec > 1e-12).sum())
                rec["delta_net_p25_worse"] = int((d_net_vec < -1e-12).sum())
        rec["delta_H_mrr25"] = round(float((h_vec - h_br).mean()), 4)
        rec["delta_G_mrr25"] = round(float((g_vec - g_br).mean()), 4)
        slices_out[sname] = rec

    dev_s = slices_out["dev_0_4"]
    ann_s = slices_out["np_annotated"]
    pub_s = slices_out["dev_pubchem_only"]
    env_s = slices_out["enveda_0_4"]
    tb_s = slices_out["timsbench"]

    if verdict_mode == "legacy":
        # Hard Track 2 Zero-Harm Gate (legacy 1 Dec 2026)
        fails: list[str] = []
        if dev_s.get("H_top1", 0.0) < 0.0:
            fails.append(f"Place-1 harm detected (H_top1={dev_s['H_top1']:+.4f})")
        if pub_s.get("n", 0) > 0 and pub_s["H_mrr25"] < -0.005:
            fails.append(f"PubChem-only harm {pub_s['H_mrr25']:+.4f} < -0.005")
        if dev_s.get("mean_gen_in_top25", 0.0) > 2.0:
            fails.append(f"Slot flooding: mean_gen_in_top25={dev_s['mean_gen_in_top25']:.2f} > 2.0")
        if fails:
            verdict, reasons = "DROP", fails
        elif ann_s.get("net_p25", 0.0) > 0.005 and (pub_s.get("n", 0) == 0 or pub_s.get("net_p25", 0.0) >= 0.0):
            verdict = "KEEP"
            reasons = [f"np_annotated Net@25%={ann_s['net_p25']:+.4f}, dev_pubchem_only Net@25%={pub_s.get('net_p25', 0.0):+.4f}, zero-harm gates pass"]
        else:
            verdict = "INCONCLUSIVE"
            reasons = [f"np_annotated Net@25%={ann_s.get('net_p25', 0.0):+.4f} (threshold +0.005)"]
    else:
        # 4 Dec 2026 Incremental / CI-Positive Bundling Gate
        fails = []
        if env_s.get("n", 0) > 0 and env_s.get("H_top1", 0.0) < 0.0:
            fails.append(f"Enveda Place-1 harm detected (enveda_0_4 H_top1={env_s['H_top1']:+.4f} < 0.0000)")
        if ann_s.get("n", 0) > 0 and ann_s.get("H_top1", 0.0) < -0.0015:
            fails.append(f"np_annotated Place-1 harm {ann_s['H_top1']:+.4f} < -0.0015")
        if pub_s.get("n", 0) > 0 and pub_s.get("H_mrr25", 0.0) < -0.005:
            fails.append(f"PubChem-only harm {pub_s['H_mrr25']:+.4f} < -0.005")
        if pub_s.get("n", 0) > 0 and pub_s.get("delta_net_p25", 0.0) < -0.0005:
            fails.append(f"dev_pubchem_only ΔNet@25%={pub_s['delta_net_p25']:+.4f} < -0.0005")
        if dev_s.get("mean_gen_in_top25", 0.0) > 3.5:
            fails.append(f"Slot flooding: mean_gen_in_top25={dev_s['mean_gen_in_top25']:.2f} > 3.5")
        for ts_name, ts_rec in (("enveda_0_4", env_s), ("timsbench", tb_s)):
            if ts_rec.get("n", 0) == 0:
                continue
            d_ts = float(ts_rec.get("delta_net_p25", 0.0))
            ci_hi_ts = float(ts_rec.get("delta_net_p25_ci95", [0.0, 0.0])[1])
            if combined_stack:
                if d_ts < 0.0:
                    fails.append(f"Real-timsTOF combined-stack regression on {ts_name} (ΔNet@25%={d_ts:+.4f} < 0.0000)")
            else:
                if d_ts < -0.0015 or ci_hi_ts < 0.0:
                    fails.append(
                        f"Real-timsTOF regression on {ts_name} (ΔNet@25%={d_ts:+.4f}, CI [{ts_rec['delta_net_p25_ci95'][0]:+.4f}, {ci_hi_ts:+.4f}])"
                    )

        ann_ci_lo = float(ann_s.get("delta_net_p25_ci95", [0.0, 0.0])[0]) if ann_s.get("n", 0) > 0 else 0.0
        zero_loss = (
            ann_s.get("n", 0) > 0
            and int(ann_s.get("delta_net_p25_worse", 0)) == 0
            and int(dev_s.get("delta_net_p25_worse", 0)) == 0
        )
        pos_env = env_s.get("n", 0) > 0 and float(env_s.get("delta_net_p25", 0.0)) > 0.0
        pos_cond_c = cond_c_recall_gain is not None and float(cond_c_recall_gain) > 0.0

        if fails:
            verdict, reasons = "DROP", fails
        elif ann_ci_lo > 0.0:
            verdict = "KEEP"
            reasons = [
                f"Incremental np_annotated ΔNet@25%={ann_s['delta_net_p25']:+.4f} "
                f"(95% CI [{ann_ci_lo:+.4f}, {ann_s['delta_net_p25_ci95'][1]:+.4f}] > 0) and all 4 Dec 2026 guards pass"
            ]
        elif zero_loss and (pos_env or pos_cond_c):
            verdict = "KEEP"
            trigger = f"enveda_0_4 ΔNet@25%={env_s.get('delta_net_p25', 0.0):+.4f}" if pos_env else f"Cond-C recall gain={cond_c_recall_gain:+.4f}"
            reasons = [f"Strictly zero-loss (worse=0) with positive {trigger} and all 4 Dec 2026 guards pass"]
        else:
            verdict = "INCONCLUSIVE"
            reasons = [
                f"Incremental np_annotated ΔNet@25%={ann_s.get('delta_net_p25', 0.0):+.4f} "
                f"(95% CI [{ann_ci_lo:+.4f}, {ann_s.get('delta_net_p25_ci95', [0.0, 0.0])[1]:+.4f}]) does not clear CI > 0 (guards passed)"
            ]

    return {
        "mode": mode,
        "tier": tier,
        "verdict_mode": verdict_mode,
        "has_baseline_lao": has_reach_base,
        "combined_stack": bool(combined_stack),
        "verdict": verdict,
        "reasons": reasons,
        "expected_board_mrr": expected_board_mrr_summary(
            {},
            mode=mode,
            lao_slices=slices_out,
            use_incremental_lao=has_reach_base,
        ),
        "slices": slices_out,
    }


def score_ranked_dir(ranked_dir: Path, truth_by_mol: Mapping[str, set[str]]) -> pd.DataFrame:
    """Compute per-molecule `place` and `rr` (MRR@25) from a live `stage.run()` output directory."""
    mol_df = pq.read_table(ranked_dir / "molecules.parquet", columns=["molecule_id"]).to_pandas()
    mids = mol_df["molecule_id"].astype(str).tolist()
    r_cols = ["molecule_id", "key", "rank"]
    r_schema = pq.read_schema(ranked_dir / "ranked.parquet").names
    has_src = "source" in r_schema or "is_generated" in r_schema
    if "source" in r_schema:
        r_cols.append("source")
    elif "is_generated" in r_schema:
        r_cols.append("is_generated")
    rk = pq.read_table(ranked_dir / "ranked.parquet", columns=r_cols).to_pandas()
    rk = rk[rk["rank"] <= CUT]

    place_map: dict[str, float] = {}
    gen_map: dict[str, int] = {}
    for mid, grp in rk.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        ans_keys = truth_by_mol.get(mid_s, ())
        grp_s = grp.sort_values("rank", kind="mergesort")
        if has_src:
            if "is_generated" in grp_s.columns:
                gen_map[mid_s] = int(grp_s["is_generated"].astype(bool).sum())
            else:
                gen_map[mid_s] = int((grp_s["source"].astype(str) != "index").sum())
        for rnk, k in zip(grp_s["rank"].to_numpy(np.int64), grp_s["key"].astype(str)):
            if k in ans_keys:
                place_map[mid_s] = float(rnk)
                break

    places = np.array([place_map.get(m, np.nan) for m in mids], dtype=np.float64)
    rr = np.where(np.isfinite(places) & (places <= CUT), 1.0 / np.where(np.isfinite(places), places, 1.0), 0.0)
    out = pd.DataFrame({"molecule_id": mids, "place": places, "rr": rr})
    if has_src:
        out["n_gen_in_top25"] = [gen_map.get(m, 0) for m in mids]
    return out


def _log_to_swarm(
    *,
    branch: str,
    track: str,
    profile: str,
    verdict: str,
    summary: str,
    metrics: Mapping[str, Any],
    artifact: str = "",
) -> bool:
    """Append judged result to `../mass-spec-swarm/runs.jsonl` using `scripts/swarm_status.py`."""
    script = ROOT / "scripts" / "swarm_status.py"
    if not script.is_file():
        return False
    try:
        commit = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = ""
    # Use `--flag=value` so arbitrary strings starting with `-` cannot be misparsed as flags.
    cmd = [
        sys.executable,
        str(script),
        "log-run",
        f"--branch={branch}",
        f"--commit={commit}",
        f"--track={track}",
        f"--profile={profile}",
        f"--verdict={verdict}",
        f"--summary={summary}",
        f"--metrics-json={json.dumps(metrics)}",
        f"--artifact={artifact}",
    ]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except OSError as exc:
        print(f"WARNING: failed to invoke swarm_status.py log-run: {exc}", file=sys.stderr)
        return False
    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "").strip()
        print(
            f"WARNING: swarm_status.py log-run exited {res.returncode} (runs.jsonl NOT updated): {err_msg}",
            file=sys.stderr,
        )
        return False
    return True


def _summarize_casmi_dataset(
    ds: str,
    var_df: pd.DataFrame,
    base_df: pd.DataFrame | None = None,
    *,
    n_boot: int = BOOT,
) -> dict[str, Any]:
    """Stratify unlocked CASMI results per AGENTS.md (`unseen_noref_annotated` / key172, `unseen_noref_pubchem_only`, `unseen_noref`, `all`)."""
    from pipeline.evaluation import catalog as eval_catalog

    mids = var_df["molecule_id"].astype(str).tolist()
    v_rr = np.nan_to_num(var_df["rr"].to_numpy(np.float64), nan=0.0)
    v_pl = var_df["place"].to_numpy(np.float64)

    b_rr: np.ndarray | None = None
    b_pl: np.ndarray | None = None
    if base_df is not None:
        b_idx = base_df.set_index(base_df["molecule_id"].astype(str))
        missing_b = [m for m in mids if m not in b_idx.index]
        if missing_b:
            raise ValueError(f"baseline CASMI dir for {ds!r} missing {len(missing_b)} molecules (e.g. {missing_b[:3]})")
        b_al = b_idx.reindex(mids)
        b_rr = np.nan_to_num(b_al["rr"].to_numpy(np.float64), nan=0.0)
        b_pl = b_al["place"].to_numpy(np.float64)

    masks: dict[str, np.ndarray] = {"all": np.ones(len(mids), dtype=bool)}
    try:
        pop = eval_catalog.population(ds)
    except Exception:
        pop = None
    if pop is not None and len(pop) > 0:
        id_col = "case_id" if "case_id" in pop.columns else "molecule_id"
        pop_u = pop.assign(_id_str=pop[id_col].astype(str)).drop_duplicates(subset=["_id_str"])
        p_idx = pop_u.set_index("_id_str").reindex(mids)
        in_pop = p_idx[id_col].notna().to_numpy()
        has_pub = "pubchem_only" in p_idx.columns
        has_tr = all(c in p_idx.columns for c in ("in_cleaned_reference", "in_legacy_tier1", "in_legacy_tier2"))
        has_nr = "n_target_references_surviving" in p_idx.columns
        pub = p_idx["pubchem_only"].fillna(False).astype(bool).to_numpy() if has_pub else np.zeros(len(mids), dtype=bool)
        if has_pub:
            masks["annotated"] = in_pop & (~pub)
            masks["pubchem_only"] = in_pop & pub
        if has_tr and has_nr:
            trained = (
                p_idx["in_cleaned_reference"].fillna(False).astype(bool).to_numpy()
                & (~p_idx["in_legacy_tier1"].fillna(False).astype(bool).to_numpy())
                & (~p_idx["in_legacy_tier2"].fillna(False).astype(bool).to_numpy())
            )
            reachable = (
                p_idx["structure_availability"].eq("independently_available").to_numpy()
                if "structure_availability" in p_idx.columns
                else np.ones(len(mids), dtype=bool)
            )
            no_ref = p_idx["n_target_references_surviving"].fillna(0).to_numpy(np.float64) == 0.0
            unseen_nr = in_pop & (~trained) & reachable & no_ref
            masks["unseen_noref"] = unseen_nr
            if has_pub:
                masks["unseen_noref_annotated"] = unseen_nr & (~pub)
                masks["unseen_noref_pubchem_only"] = unseen_nr & pub

    strata_out: dict[str, Any] = {}
    for sname, m in masks.items():
        n_s = int(m.sum())
        if n_s == 0:
            strata_out[sname] = {"n": 0}
            continue
        if b_rr is not None and b_pl is not None:
            strata_out[sname] = paired_boot(b_rr[m], v_rr[m], b_pl[m], v_pl[m], n_boot=n_boot)
        else:
            strata_out[sname] = {
                "n": n_s,
                "mrr25": round(float(v_rr[m].mean()), 4),
                "top1": int((v_pl[m] == 1).sum()),
                "hit25": round(float((np.isfinite(v_pl[m]) & (v_pl[m] <= CUT)).mean()), 4),
            }

    top = strata_out["all"]
    return {
        "n": int(len(mids)),
        "mrr25": top["variant"] if (b_rr is not None and "variant" in top) else top.get("mrr25", 0.0),
        "top1": top["top1_var"] if (b_rr is not None and "top1_var" in top) else top.get("top1", 0),
        "hit25": top["hit25_var"] if (b_rr is not None and "hit25_var" in top) else top.get("hit25", 0.0),
        "paired": b_rr is not None,
        "board_forecast_stratum": (
            "unseen_noref_annotated"
            if "unseen_noref_annotated" in strata_out
            else ("annotated" if "annotated" in strata_out else "all")
        ),
        "strata": strata_out,
    }


def _load_truth_keys(datasets: Sequence[str], *, base: pd.DataFrame | None = None) -> dict[str, set[str]]:
    """Load complete accepted answer keys `{molecule_id: set(metric_key)}` for live scoring.

    Reads the official evaluation catalog (`catalog.answers(ds)`: `case_id` -> `set(metric_key)`)
    so ALL molecules (including the 235 dev 0–4 molecules whose answers were missed by the legacy
    `setrank_cache` shortlist and all multi-answer cases) are covered accurately, and merges any
    `base.loc[base["is_answer"]]` entries as additive fallback for synthetic test cubes.
    """
    from pipeline.evaluation import catalog as eval_catalog

    truth: dict[str, set[str]] = {}
    for ds in datasets:
        try:
            ans = eval_catalog.answers(ds)
        except Exception:
            if base is None:
                raise
            continue
        id_col = "case_id" if "case_id" in ans.columns else "molecule_id"
        k_col = "metric_key" if "metric_key" in ans.columns else "key"
        for cid, grp in ans.groupby(id_col, sort=False):
            truth.setdefault(str(cid), set()).update(grp[k_col].astype(str).tolist())

    if base is not None and "is_answer" in base.columns:
        sub_ans = base.loc[base["is_answer"].to_numpy(bool), ["molecule_id", "key"]]
        for mid, k in zip(sub_ans["molecule_id"].astype(str), sub_ans["key"].astype(str)):
            truth.setdefault(mid, set()).add(k)
    return truth


def _load_frozen_baseline(cdir: Path, manifest: Mapping[str, Any], name: str) -> pd.DataFrame | None:
    """Load and SHA-256-verify a manifest-sealed frozen baseline from `cdir/baselines/`, or return None."""
    binfo = manifest.get("baselines", {}).get(name)
    if binfo is None:
        return None
    jp = DC._check_within_dir(cdir, cdir / binfo["json"])
    if not jp.is_file():
        raise FileNotFoundError(f"missing frozen baseline json for {name!r}: {jp}")
    if DC.file_sha256(jp) != binfo["json_sha256"]:
        raise ValueError(f"SHA-256 mismatch on frozen baseline json {name!r}")
    bmeta = json.loads(jp.read_text(encoding="utf-8"))
    pp = DC._check_within_dir(cdir, cdir / bmeta["per_mol_parquet"])
    if not pp.is_file():
        raise FileNotFoundError(f"missing frozen baseline parquet for {name!r}: {pp}")
    if DC.file_sha256(pp) != binfo["per_mol_sha256"]:
        raise ValueError(f"SHA-256 mismatch on frozen baseline parquet {name!r}")
    return pq.read_table(pp).to_pandas()


def freeze_baseline(
    cube_dir: Path,
    name: str,
    spec: Mapping[str, Any],
    *,
    hook: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compute and freeze a named baseline (`baselines/<name>.json` + `_per_mol.parquet`) inside a writable cube."""
    DC._check_not_readonly_inputs(cube_dir)
    name = DC._validate_safe_name(name, kind="baseline name")
    want_chans = needed_channels_for_spec(spec)
    manifest, molecules, base, channels = DC.load_cube(cube_dir, channels=want_chans)
    pm = score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", modes=LIB_MODES, hook=hook, cube_dir=cube_dir)
    pm_path = DC._check_within_dir(cube_dir / "baselines", cube_dir / "baselines" / f"{name}_per_mol.parquet")
    DC._atomic_write_parquet(pm_path, pm)

    # Compute summary means on dev04 slices for quick reference
    masks = build_slice_masks(molecules, tier="dev04")
    summary: dict[str, dict[str, float]] = {}
    for mode in LIB_MODES:
        rr = np.nan_to_num(pm[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        summary[mode] = {s: round(float(rr[m].mean()), 4) for s, m in masks.items() if int(m.sum()) > 0}

    portable_spec = dict(spec)
    if portable_spec.get("combiner_json"):
        portable_spec["combiner_json"] = _portable_combiner_ref(portable_spec["combiner_json"], cube_dir=cube_dir)

    meta_b = {
        "name": name,
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec": portable_spec,
        "per_mol_parquet": f"baselines/{name}_per_mol.parquet",
        "per_mol_sha256": DC.file_sha256(pm_path),
        "summary_dev04": summary,
    }
    json_path = DC._check_within_dir(cube_dir / "baselines", cube_dir / "baselines" / f"{name}.json")
    DC._atomic_write_json(json_path, meta_b)

    manifest.setdefault("baselines", {})[name] = {
        "json": f"baselines/{name}.json",
        "json_sha256": DC.file_sha256(json_path),
        "per_mol_sha256": meta_b["per_mol_sha256"],
    }
    DC._atomic_write_json(cube_dir / "manifest.json", manifest)
    return meta_b


def _format_table(label: str, tier: str, baseline_name: str, verdict: str, reasons: Sequence[str], report: Mapping[str, Mapping[str, Any]], elapsed_s: float) -> str:
    lines = [
        f"=== JUDGE [{verdict}] {label} vs {baseline_name} (tier={tier}, {elapsed_s:.2f}s) ===",
        f"Reason: {'; '.join(reasons)}",
    ]
    key_slices = ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "np_annotated", "dev_pubchem_only", "np_light_le348", "np_heavy_gt348", "enveda_light_le348", "enveda_heavy_gt348", *REPORT_ONLY_SLICES)
    for mode in report:
        lines.append(f"\n  [{mode}]")
        lines.append(f"  {'Slice':<20s} {'N':>5s} {'Base':>7s} {'Var':>7s} {'Diff':>8s}  {'95% CI':<19s} {'+/-':>8s} {'T1 b->v':>11s}")
        for s in key_slices:
            r = report[mode].get(s, {})
            if r.get("n", 0) == 0:
                continue
            ci_s = f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
            pm_s = f"+{r['better']}/-{r['worse']}"
            t1_s = f"{r['top1_base']}->{r['top1_var']}"
            lines.append(f"  {s:<20s} {r['n']:5d} {r['base']:7.4f} {r['variant']:7.4f} {r['diff']:+8.4f}  {ci_s:<19s} {pm_s:>8s} {t1_s:>11s}")
    return "\n".join(lines)


def _current_git_branch() -> str:
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Frozen multi-agent judge for dev04_cube, live dirs, and Track 2 LAO.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("cube", help="Evaluate an arrangement spec/preset/hook directly on dev04_cube")
    pc.add_argument("--cube", type=Path, default=None)
    pc.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    pc.add_argument("--baseline", default="wave_d_s4_t1a", help="Frozen baseline name or preset name (default: wave_d_s4_t1a)")
    pc.add_argument("--preset", default="wave_d_s4_t1a", help="Base preset arrangement (default: wave_d_s4_t1a)")
    pc.add_argument("--spec", type=Path, default=None, help="JSON arrangement spec (overrides --preset)")
    pc.add_argument("--override", action="append", default=[], help="KEY=VALUE overrides on spec")
    pc.add_argument("--hook", default=None, help="Optional Python hook 'module.path:fn'")
    pc.add_argument("--modes", default="noref,twins,nolib")
    pc.add_argument("--boot", type=int, default=BOOT)
    pc.add_argument("--branch", default=None)
    pc.add_argument("--track", choices=VALID_TRACKS, default="other")
    pc.add_argument("--out-json", type=Path, default=None)
    pc.add_argument("--json", action="store_true")
    pc.add_argument("--no-log", action="store_true")

    pf = sub.add_parser("freeze-baseline", help="Freeze a preset or JSON spec as a named baseline in a writable cube")
    pf.add_argument("--cube", type=Path, required=True)
    pf.add_argument("--name", required=True)
    pf.add_argument("--preset", default=None)
    pf.add_argument("--spec", type=Path, default=None)
    pf.add_argument("--override", action="append", default=[])
    pf.add_argument("--hook", default=None)

    pd_ = sub.add_parser("dirs", help="Evaluate live stage.run() output directories against live baseline dirs, a frozen baseline snapshot, or a cube baseline")
    pd_.add_argument("--cube", type=Path, default=None)
    pd_.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    pd_.add_argument("--baseline", default="wave_d_s4_t1a")
    pd_.add_argument("--baseline-profile", default=None, help="Frozen read-only baseline snapshot profile name (via frozen_baselines.py)")
    pd_.add_argument("--frozen-baselines-dir", type=Path, default=None, help="Optional root directory for frozen baseline snapshots")
    pd_.add_argument("--base-noref-dir", type=Path, default=None, help="Live baseline noref output dir (required for KEEP verdict on live dirs)")
    pd_.add_argument("--base-twins-dir", type=Path, default=None, help="Live baseline twins output dir (pair with --twins-dir)")
    pd_.add_argument("--base-nolib-dir", type=Path, default=None, help="Live baseline nolib output dir (pair with --nolib-dir)")
    pd_.add_argument("--noref-dir", type=Path, required=True, help="Root dir containing <dataset>/ranked.parquet")
    pd_.add_argument("--twins-dir", type=Path, default=None)
    pd_.add_argument("--nolib-dir", type=Path, default=None)
    pd_.add_argument("--datasets", default=",".join(DC.DEV_DATASETS))
    pd_.add_argument("--casmi-locked", action="store_true")
    pd_.add_argument("--reviewer-pass-record", type=Path, default=None)
    pd_.add_argument("--boot", type=int, default=BOOT)
    pd_.add_argument("--branch", default=None)
    pd_.add_argument("--track", choices=VALID_TRACKS, default="other")
    pd_.add_argument("--out-json", type=Path, default=None)
    pd_.add_argument("--json", action="store_true")
    pd_.add_argument("--no-log", action="store_true")

    pl = sub.add_parser("lao", help="Track 2 Leave-Answer-Out gate (Condition A Harm + Condition B Gain)")
    pl.add_argument("--cube", type=Path, default=None)
    pl.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    pl.add_argument("--baseline", default="wave_d_s4_t1a")
    pl.add_argument("--baseline-profile", default=None, help="Frozen read-only baseline snapshot profile name for Condition A baseline")
    pl.add_argument("--frozen-baselines-dir", type=Path, default=None, help="Optional root directory for frozen baseline snapshots")
    pl.add_argument("--base-a-dir", type=Path, default=None, help="Live baseline Condition A dir (required for KEEP verdict on live LAO)")
    pl.add_argument("--base-b-dir", type=Path, default=None, help="Optional current Reach baseline Condition B dir for incremental paired bootstrap")
    pl.add_argument("--baseline-lao", type=Path, default=None, help="Path to current Reach baseline LAO (dir with cond_a/cond_b, per-mol parquet, or judge.py lao JSON with per_mol/paths); defaults --verdict-mode to incremental")
    pl.add_argument("--verdict-mode", choices=("legacy", "incremental"), default=None, help="LAO verdict mode (default: incremental when --baseline-lao or --base-b-dir is set, else legacy)")
    pl.add_argument("--cond-c-recall-gain", type=float, default=None, help="Optional Condition-C recall gain for zero-loss incremental KEEP path")
    pl.add_argument("--combined-stack", action="store_true", help="Require real-timsTOF delta >= 0.0000 (combined stack rule)")
    pl.add_argument("--save-per-mol-parquet", type=Path, default=None, help="Optional path to write per-molecule LAO table for future --baseline-lao reuse")
    pl.add_argument("--cond-a-dir", type=Path, required=True, help="Root dir containing <dataset>/ranked.parquet for Condition A")
    pl.add_argument("--cond-b-dir", type=Path, required=True, help="Root dir containing <dataset>/ranked.parquet for Condition B")
    pl.add_argument("--mode", choices=LIB_MODES, default="noref")
    pl.add_argument("--boot", type=int, default=BOOT)
    pl.add_argument("--branch", default=None)
    pl.add_argument("--track", choices=VALID_TRACKS, default="track2")
    pl.add_argument("--out-json", type=Path, default=None)
    pl.add_argument("--json", action="store_true")
    pl.add_argument("--no-log", action="store_true")

    args = p.parse_args(argv)
    t0 = time.monotonic()

    if args.cmd == "freeze-baseline":
        cdir = DC.resolve_cube_dir(args.cube)
        spec = json.loads(args.spec.read_text(encoding="utf-8")) if args.spec else preset_arrangement(args.preset or args.name, cube_dir=cdir)
        spec = apply_overrides(spec, args.override, allow_hook_keys=bool(args.hook))
        res = freeze_baseline(cdir, args.name, spec, hook=load_hook(args.hook))
        print(json.dumps({"frozen": res["name"], "summary_dev04": res["summary_dev04"]}, indent=2))
        return 0

    if args.cmd == "cube":
        cdir = DC.resolve_cube_dir(args.cube)
        manifest_raw = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        spec = json.loads(args.spec.read_text(encoding="utf-8")) if args.spec else preset_arrangement(args.preset, cube_dir=cdir)
        spec = apply_overrides(spec, args.override, allow_hook_keys=bool(args.hook))
        hook = load_hook(args.hook)

        base_pm = _load_frozen_baseline(cdir, manifest_raw, args.baseline)
        need_chans = set(needed_channels_for_spec(spec))
        base_spec = None
        if base_pm is None:
            base_spec = preset_arrangement(args.baseline, cube_dir=cdir)
            need_chans.update(needed_channels_for_spec(base_spec))

        _, molecules, base, channels = DC.load_cube(cdir, channels=sorted(need_chans))
        if base_pm is None:
            assert base_spec is not None
            base_pm = score_arrangement_on_cube(molecules, base, channels, base_spec, tier=args.tier, modes=modes, cube_dir=cdir)

        var_pm = score_arrangement_on_cube(molecules, base, channels, spec, tier=args.tier, modes=modes, hook=hook, cube_dir=cdir)
        report = compare_per_molecule(molecules, base_pm, var_pm, tier=args.tier, modes=modes, n_boot=args.boot)
        verdict, reasons = decide_verdict(report, tier=args.tier)
        elapsed = time.monotonic() - t0
        label = str(spec.get("name", args.preset))
        payload = {
            "mode": "cube",
            "tier": args.tier,
            "baseline": args.baseline,
            "candidate": label,
            "spec": spec,
            "verdict": verdict,
            "reasons": reasons,
            "ci_positive_bundling": ci_positive_bundling_diagnostic(report),
            "expected_board_mrr": expected_board_mrr_summary(report),
            "elapsed_s": round(elapsed, 3),
            "report": report,
        }
        if args.out_json:
            DC._atomic_write_json(args.out_json, payload)
        if not args.no_log:
            nr = report.get("noref", {})
            summary = (
                f"[{args.tier}] {label} vs {args.baseline}: "
                f"NP04={nr.get('np_0_4',{}).get('diff',0):+.4f}, "
                f"Env={nr.get('enveda_0_4',{}).get('diff',0):+.4f}, "
                f"Light={nr.get('np_light_le348',{}).get('diff',0):+.4f}, "
                f"CHO={nr.get('np_cho',{}).get('diff',0):+.4f}, "
                f"PubOnly={nr.get('dev_pubchem_only',{}).get('diff',0):+.4f}"
            )
            _log_to_swarm(
                branch=args.branch or _current_git_branch(),
                track=args.track,
                profile=label,
                verdict=verdict,
                summary=summary,
                metrics={"tier": args.tier, "np04_noref_diff": nr.get("np_0_4", {}).get("diff"), "enveda_noref_diff": nr.get("enveda_0_4", {}).get("diff")},
                artifact=str(args.out_json) if args.out_json else "",
            )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_format_table(label, args.tier, args.baseline, verdict, reasons, report, elapsed))
        return 0

    if args.cmd == "dirs":
        ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
        enforce_casmi_guard(ds_list, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)
        has_casmi = any("casmi" in d.lower() for d in ds_list)
        dir_map = {"noref": args.noref_dir}
        if args.twins_dir:
            dir_map["twins"] = args.twins_dir
        if args.nolib_dir:
            dir_map["nolib"] = args.nolib_dir

        base_dir_map: dict[str, Path] = {}
        if args.base_noref_dir:
            base_dir_map["noref"] = args.base_noref_dir
        if args.base_twins_dir:
            base_dir_map["twins"] = args.base_twins_dir
        if args.base_nolib_dir:
            base_dir_map["nolib"] = args.base_nolib_dir

        if args.baseline_profile and base_dir_map:
            raise ValueError("cannot combine --baseline-profile with --base-*-dir; choose one baseline source")

        frozen_base_dirs: dict[tuple[str, str], Path] | None = None
        frozen_meta: dict[str, Any] | None = None
        if args.baseline_profile:
            from pipeline.evaluation import frozen_baselines as FB

            frozen_base_dirs, frozen_meta = FB.resolve_baseline_dirs_with_meta(
                args.baseline_profile,
                ds_list,
                list(dir_map.keys()),
                root=args.frozen_baselines_dir,
                casmi_locked=args.casmi_locked,
                reviewer_pass_record=args.reviewer_pass_record,
                verify_hashes=True,
            )

        def _resolve_ds_dir(root_d: Path, ds: str, mode: str | None = None) -> Path:
            cand_ds = root_d / ds
            if (cand_ds / "ranked.parquet").is_file():
                return cand_ds
            if mode is not None and (cand_ds / mode / "ranked.parquet").is_file():
                return cand_ds / mode
            if len(ds_list) == 1 and (root_d / "ranked.parquet").is_file():
                return root_d
            raise FileNotFoundError(f"ranked.parquet not found for dataset {ds!r} under {root_d}")

        if has_casmi:
            truth_c = _load_truth_keys(ds_list, base=None)
            casmi_summary: dict[str, dict[str, Any]] = {}
            for mode, root_d in dir_map.items():
                mode_out: dict[str, Any] = {}
                b_root = base_dir_map.get(mode)
                for ds in ds_list:
                    df_v = score_ranked_dir(_resolve_ds_dir(root_d, ds, mode=mode), truth_c)
                    if frozen_base_dirs is not None:
                        df_b = score_ranked_dir(frozen_base_dirs[(ds, mode)], truth_c)
                    elif b_root is not None:
                        df_b = score_ranked_dir(_resolve_ds_dir(b_root, ds, mode=mode), truth_c)
                    else:
                        df_b = None
                    mode_out[ds] = _summarize_casmi_dataset(ds, df_v, df_b, n_boot=args.boot)
                casmi_summary[mode] = mode_out
            payload = {
                "mode": "dirs",
                "casmi_locked_unlocked": True,
                "reviewer_pass_record": str(args.reviewer_pass_record),
                "baseline_profile": args.baseline_profile,
                "agents_md_note": "Judge board moves by paired unseen_noref_annotated (key172), never whole-dataset averages.",
                "datasets": ds_list,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "summary": casmi_summary,
            }
            if args.out_json:
                DC._atomic_write_json(args.out_json, payload)
            print(json.dumps(payload, indent=2))
            return 0

        DC.assert_no_casmi(ds_list)
        cdir = DC.resolve_cube_dir(args.cube)
        manifest_raw = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))

        if frozen_base_dirs is not None:
            assert frozen_meta is not None
            live_vs_cube_baseline = not bool(frozen_meta["all_live_stage_run"])
            baseline_source = str(frozen_meta["effective_source"])
            _, molecules, base, _ = DC.load_cube(cdir, channels=[])
            base_pm = None
        elif len(base_dir_map) > 0:
            missing_modes = [m for m in dir_map if m not in base_dir_map]
            if missing_modes:
                raise ValueError(
                    f"when using --base-*-dir, supply matching baseline dir(s) for all evaluated modes (missing: {missing_modes})"
                )
            live_vs_cube_baseline = False
            baseline_source = "live_dirs"
            _, molecules, base, _ = DC.load_cube(cdir, channels=[])
            base_pm = None
        else:
            live_vs_cube_baseline = True
            baseline_source = "dev04_cube"
            base_pm = _load_frozen_baseline(cdir, manifest_raw, args.baseline)
            if base_pm is None:
                base_spec = preset_arrangement(args.baseline, cube_dir=cdir)
                _, molecules, base, channels = DC.load_cube(cdir, channels=needed_channels_for_spec(base_spec))
                base_pm = score_arrangement_on_cube(molecules, base, channels, base_spec, tier=args.tier, modes=list(dir_map.keys()), cube_dir=cdir)
            else:
                _, molecules, base, _ = DC.load_cube(cdir, channels=[])

        truth = _load_truth_keys(ds_list, base=base)
        mol_sub = molecules[molecules["dataset"].astype(str).isin(ds_list)].reset_index(drop=True)
        mids_sub = mol_sub["molecule_id"].astype(str).tolist()
        req_mids = set(
            mol_sub.loc[
                (mol_sub["fold"].astype(str) != "external_check")
                & (mol_sub["in_fast_canary"].to_numpy(bool) if args.tier == "fast" else True),
                "molecule_id",
            ].astype(str)
        )

        def _collect_mode_table(
            m_dirs: Mapping[str, Path] | None,
            tag: str,
            *,
            pair_dirs: Mapping[tuple[str, str], Path] | None = None,
            modes_list: Sequence[str] | None = None,
        ) -> pd.DataFrame:
            tbl = pd.DataFrame({"molecule_id": mids_sub})
            iter_modes = list(modes_list) if modes_list is not None else list((m_dirs or {}).keys())
            for mode in iter_modes:
                pmap, rmap = {}, {}
                for ds in ds_list:
                    if pair_dirs is not None:
                        target_d = pair_dirs[(ds, mode)]
                    else:
                        assert m_dirs is not None
                        target_d = _resolve_ds_dir(m_dirs[mode], ds, mode=mode)
                    df_m = score_ranked_dir(target_d, truth)
                    for mid, pl, rr in zip(df_m["molecule_id"], df_m["place"], df_m["rr"]):
                        pmap[str(mid)] = float(pl)
                        rmap[str(mid)] = float(rr)
                missing_m = sorted(req_mids - set(pmap))
                if missing_m:
                    raise ValueError(
                        f"incomplete {tag} ranked output for mode {mode!r}: missing {len(missing_m)} of {len(req_mids)} "
                        f"required molecules (e.g. {missing_m[:5]})"
                    )
                tbl[f"place_{mode}"] = [pmap.get(m, np.nan) for m in mids_sub]
                tbl[f"rr_{mode}"] = [rmap.get(m, np.nan) for m in mids_sub]
            return tbl

        modes = list(dir_map.keys())
        var_pm = _collect_mode_table(dir_map, "candidate")
        if frozen_base_dirs is not None:
            base_pm = _collect_mode_table(None, f"frozen baseline ({args.baseline_profile})", pair_dirs=frozen_base_dirs, modes_list=modes)
        elif len(base_dir_map) > 0:
            base_pm = _collect_mode_table(base_dir_map, "baseline")
        assert base_pm is not None

        report = compare_per_molecule(mol_sub, base_pm, var_pm, tier=args.tier, modes=modes, n_boot=args.boot)
        verdict, reasons = decide_verdict(report, tier=args.tier)
        if live_vs_cube_baseline:
            warn_msg = (
                "live stage.run() dirs compared against cached setrank_cache dev04_cube baseline "
                "(pass --base-noref-dir / --base-twins-dir or a live-registered --baseline-profile for an apples-to-apples live gate)"
            )
            print(f"WARNING: {warn_msg}", file=sys.stderr)
            if verdict == "KEEP":
                verdict = "INCONCLUSIVE"
                reasons = [*reasons, f"capped from KEEP: {warn_msg}"]
            else:
                reasons = [*reasons, f"note: {warn_msg}"]
        elapsed = time.monotonic() - t0
        if args.baseline_profile:
            base_label = f"{args.baseline_profile} (frozen:{baseline_source})"
        elif len(base_dir_map) > 0:
            base_label = str(args.base_noref_dir.name)
        else:
            base_label = args.baseline
        payload = {
            "mode": "dirs",
            "tier": args.tier,
            "baseline": base_label,
            "baseline_profile": args.baseline_profile,
            "baseline_source": baseline_source,
            "live_vs_cube_baseline": live_vs_cube_baseline,
            "datasets": ds_list,
            "verdict": verdict,
            "reasons": reasons,
            "ci_positive_bundling": ci_positive_bundling_diagnostic(report),
            "expected_board_mrr": expected_board_mrr_summary(report),
            "elapsed_s": round(elapsed, 3),
            "report": report,
        }
        if args.out_json:
            DC._atomic_write_json(args.out_json, payload)
        if not args.no_log:
            nr = report.get("noref", {})
            _log_to_swarm(
                branch=args.branch or _current_git_branch(),
                track=args.track,
                profile=str(args.noref_dir.name),
                verdict=verdict,
                summary=f"[dirs/{args.tier}] NP04={nr.get('np_0_4',{}).get('diff',0):+.4f}, Env={nr.get('enveda_0_4',{}).get('diff',0):+.4f}",
                metrics={"tier": args.tier, "np04_noref_diff": nr.get("np_0_4", {}).get("diff"), "live_vs_cube_baseline": live_vs_cube_baseline},
                artifact=str(args.out_json) if args.out_json else str(args.noref_dir),
            )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(_format_table(args.noref_dir.name, args.tier, base_label, verdict, reasons, report, elapsed))
        return 0

    if args.cmd == "lao":
        if args.baseline_profile and args.base_a_dir is not None:
            raise ValueError("cannot combine --baseline-profile with --base-a-dir; choose one baseline source")
        cdir = DC.resolve_cube_dir(args.cube)
        manifest_raw = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        frozen_lao_dirs: dict[tuple[str, str], Path] | None = None
        frozen_lao_meta: dict[str, Any] | None = None
        base_pm: pd.DataFrame | None = None
        if args.baseline_profile:
            from pipeline.evaluation import frozen_baselines as FB

            frozen_lao_dirs, frozen_lao_meta = FB.resolve_baseline_dirs_with_meta(
                args.baseline_profile,
                DC.DEV_DATASETS,
                [args.mode],
                root=args.frozen_baselines_dir,
                casmi_locked=False,
                reviewer_pass_record=None,
                verify_hashes=True,
            )
            live_vs_cube_baseline = not bool(frozen_lao_meta["all_live_stage_run"])
            _, molecules, base, _ = DC.load_cube(cdir, channels=[])
        elif args.base_a_dir is not None:
            live_vs_cube_baseline = False
            _, molecules, base, _ = DC.load_cube(cdir, channels=[])
        else:
            live_vs_cube_baseline = True
            base_pm = _load_frozen_baseline(cdir, manifest_raw, args.baseline)
            if base_pm is None:
                base_spec = preset_arrangement(args.baseline, cube_dir=cdir)
                _, molecules, base, channels = DC.load_cube(cdir, channels=needed_channels_for_spec(base_spec))
                base_pm = score_arrangement_on_cube(molecules, base, channels, base_spec, tier=args.tier, modes=[args.mode], cube_dir=cdir)
            else:
                _, molecules, base, _ = DC.load_cube(cdir, channels=[])

        truth = _load_truth_keys(DC.DEV_DATASETS, base=base)

        def _collect_dir(root_d: Path) -> pd.DataFrame:
            parts = []
            for ds in DC.DEV_DATASETS:
                sub_d = root_d / ds
                if (sub_d / "ranked.parquet").is_file():
                    parts.append(score_ranked_dir(sub_d, truth))
                elif (sub_d / args.mode / "ranked.parquet").is_file():
                    parts.append(score_ranked_dir(sub_d / args.mode, truth))
            if not parts and (root_d / "ranked.parquet").is_file():
                parts.append(score_ranked_dir(root_d, truth))
            if not parts:
                raise FileNotFoundError(f"no ranked.parquet found under {root_d}")
            df_all = pd.concat(parts, ignore_index=True)
            out = pd.DataFrame({
                "molecule_id": df_all["molecule_id"].astype(str),
                f"place_{args.mode}": df_all["place"].to_numpy(np.float64),
                f"rr_{args.mode}": df_all["rr"].to_numpy(np.float64),
            })
            if "n_gen_in_top25" in df_all.columns:
                out["n_gen_in_top25"] = df_all["n_gen_in_top25"].to_numpy(np.float64)
            return out

        if frozen_lao_dirs is not None:
            parts_fb = [score_ranked_dir(frozen_lao_dirs[(ds, args.mode)], truth) for ds in DC.DEV_DATASETS]
            df_fb = pd.concat(parts_fb, ignore_index=True)
            base_pm = pd.DataFrame({
                "molecule_id": df_fb["molecule_id"].astype(str),
                f"place_{args.mode}": df_fb["place"].to_numpy(np.float64),
                f"rr_{args.mode}": df_fb["rr"].to_numpy(np.float64),
            })
        elif args.base_a_dir is not None:
            base_pm = _collect_dir(args.base_a_dir)
        assert base_pm is not None
        var_A = _collect_dir(args.cond_a_dir)
        var_B = _collect_dir(args.cond_b_dir)

        base_reach_A: pd.DataFrame | None = None
        base_reach_B: pd.DataFrame | None = None
        if args.baseline_lao is not None:
            bl_path = args.baseline_lao
            if bl_path.is_dir():
                ca = bl_path / "cond_a" if (bl_path / "cond_a").is_dir() else (bl_path / "condA")
                cb = bl_path / "cond_b" if (bl_path / "cond_b").is_dir() else (bl_path / "condB")
                if not ca.is_dir() or not cb.is_dir():
                    raise FileNotFoundError(
                        f"--baseline-lao dir {bl_path} must contain cond_a/cond_b (or condA/condB) subdirectories"
                    )
                base_reach_A = _collect_dir(ca)
                base_reach_B = _collect_dir(cb)
            elif bl_path.suffix == ".parquet":
                pm_bl = pq.read_table(bl_path).to_pandas()
                base_reach_A = pd.DataFrame({
                    "molecule_id": pm_bl["molecule_id"].astype(str),
                    f"place_{args.mode}": pm_bl["place_A"].to_numpy(np.float64),
                    f"rr_{args.mode}": pm_bl["rr_A"].to_numpy(np.float64),
                })
                base_reach_B = pd.DataFrame({
                    "molecule_id": pm_bl["molecule_id"].astype(str),
                    f"place_{args.mode}": pm_bl["place_B"].to_numpy(np.float64),
                    f"rr_{args.mode}": pm_bl["rr_B"].to_numpy(np.float64),
                })
            elif bl_path.suffix == ".json":
                bl_meta = json.loads(bl_path.read_text(encoding="utf-8"))
                if bl_meta.get("per_mol_parquet"):
                    pp = Path(bl_meta["per_mol_parquet"])
                    if not pp.is_absolute():
                        pp = bl_path.parent / pp
                    pm_bl = pq.read_table(pp).to_pandas()
                    base_reach_A = pd.DataFrame({
                        "molecule_id": pm_bl["molecule_id"].astype(str),
                        f"place_{args.mode}": pm_bl["place_A"].to_numpy(np.float64),
                        f"rr_{args.mode}": pm_bl["rr_A"].to_numpy(np.float64),
                    })
                    base_reach_B = pd.DataFrame({
                        "molecule_id": pm_bl["molecule_id"].astype(str),
                        f"place_{args.mode}": pm_bl["place_B"].to_numpy(np.float64),
                        f"rr_{args.mode}": pm_bl["rr_B"].to_numpy(np.float64),
                    })
                elif bl_meta.get("cond_a_dir") and bl_meta.get("cond_b_dir"):
                    base_reach_A = _collect_dir(Path(bl_meta["cond_a_dir"]))
                    base_reach_B = _collect_dir(Path(bl_meta["cond_b_dir"]))
                elif isinstance(bl_meta.get("per_mol"), dict):
                    pm_dict = bl_meta["per_mol"]
                    mids_bl = list(pm_dict.keys())
                    base_reach_A = pd.DataFrame({
                        "molecule_id": mids_bl,
                        f"place_{args.mode}": [float(pm_dict[m].get("place_a", np.nan)) for m in mids_bl],
                        f"rr_{args.mode}": [float(pm_dict[m].get("rr_a", 0.0)) for m in mids_bl],
                    })
                    base_reach_B = pd.DataFrame({
                        "molecule_id": mids_bl,
                        f"place_{args.mode}": [float(pm_dict[m].get("place_b", np.nan)) for m in mids_bl],
                        f"rr_{args.mode}": [float(pm_dict[m].get("rr_b", 0.0)) for m in mids_bl],
                    })
                else:
                    raise ValueError(
                        f"--baseline-lao JSON {bl_path} must include per_mol_parquet, cond_a_dir+cond_b_dir, or per_mol for paired bootstrap"
                    )
            else:
                raise ValueError(f"unsupported --baseline-lao path: {bl_path}")

        if args.base_b_dir is not None:
            base_reach_B = _collect_dir(args.base_b_dir)
            if base_reach_A is None and args.base_a_dir is not None:
                base_reach_A = base_pm

        eff_verdict_mode = args.verdict_mode or (
            "incremental" if (args.baseline_lao is not None or args.base_b_dir is not None) else "legacy"
        )

        # Restrict evaluation to molecules present in Condition A, Condition B, and live/frozen base_a_dir (if given)
        shared_mids = set(var_A["molecule_id"].astype(str)) & set(var_B["molecule_id"].astype(str))
        if args.base_a_dir is not None or frozen_lao_dirs is not None:
            shared_mids &= set(base_pm["molecule_id"].astype(str))
        if base_reach_A is not None:
            shared_mids &= set(base_reach_A["molecule_id"].astype(str))
        if base_reach_B is not None:
            shared_mids &= set(base_reach_B["molecule_id"].astype(str))
        mol_sub = molecules[molecules["molecule_id"].astype(str).isin(shared_mids)].reset_index(drop=True)
        res = evaluate_lao(
            mol_sub,
            base_pm,
            var_A,
            var_B,
            base_reach_A=base_reach_A,
            base_reach_B=base_reach_B,
            tier=args.tier,
            mode=args.mode,
            verdict_mode=eff_verdict_mode,
            cond_c_recall_gain=args.cond_c_recall_gain,
            combined_stack=args.combined_stack,
            n_boot=args.boot,
        )
        res["live_vs_cube_baseline"] = live_vs_cube_baseline
        res["cond_a_dir"] = str(args.cond_a_dir)
        res["cond_b_dir"] = str(args.cond_b_dir)
        if args.baseline_lao is not None:
            res["baseline_lao"] = str(args.baseline_lao)
        if args.save_per_mol_parquet is not None:
            mids_sub = mol_sub["molecule_id"].astype(str).tolist()
            vA_i = var_A.set_index(var_A["molecule_id"].astype(str)).reindex(mids_sub)
            vB_i = var_B.set_index(var_B["molecule_id"].astype(str)).reindex(mids_sub)
            pm_out = pd.DataFrame({
                "molecule_id": mids_sub,
                "place_A": vA_i[f"place_{args.mode}"].to_numpy(np.float64),
                "rr_A": np.nan_to_num(vA_i[f"rr_{args.mode}"].to_numpy(np.float64), nan=0.0),
                "place_B": vB_i[f"place_{args.mode}"].to_numpy(np.float64),
                "rr_B": np.nan_to_num(vB_i[f"rr_{args.mode}"].to_numpy(np.float64), nan=0.0),
                "n_gen_in_top25": vA_i["n_gen_in_top25"].to_numpy(np.float64) if "n_gen_in_top25" in vA_i.columns else np.zeros(len(mids_sub)),
            })
            DC._atomic_write_parquet(args.save_per_mol_parquet, pm_out)
            res["per_mol_parquet"] = str(args.save_per_mol_parquet)
        if args.baseline_profile:
            res["baseline_profile"] = args.baseline_profile
            res["baseline_source"] = str((frozen_lao_meta or {}).get("effective_source", "unknown"))
        if live_vs_cube_baseline:
            warn_msg = (
                "live Condition A dir compared against cached setrank_cache dev04_cube baseline "
                "(pass --base-a-dir or a live-registered --baseline-profile for apples-to-apples live zero-harm gating)"
            )
            print(f"WARNING: {warn_msg}", file=sys.stderr)
            if res["verdict"] == "KEEP":
                res["verdict"] = "INCONCLUSIVE"
                res["reasons"] = [*res["reasons"], f"capped from KEEP: {warn_msg}"]
            else:
                res["reasons"] = [*res["reasons"], f"note: {warn_msg}"]
        if args.out_json:
            DC._atomic_write_json(args.out_json, res)
        if not args.no_log:
            ann_s = res["slices"].get("np_annotated", {})
            pub_s = res["slices"].get("dev_pubchem_only", {})
            _log_to_swarm(
                branch=args.branch or _current_git_branch(),
                track=args.track,
                profile=args.cond_a_dir.name,
                verdict=res["verdict"],
                summary=f"[LAO/{args.tier}] Ann Net@25%={ann_s.get('net_p25',0):+.4f} (G={ann_s.get('G_mrr25',0):+.4f}), PubOnly H={pub_s.get('H_mrr25',0):+.4f}",
                metrics={"lao": True, "ann_net_p25": ann_s.get("net_p25"), "pub_H": pub_s.get("H_mrr25"), "live_vs_cube_baseline": live_vs_cube_baseline},
                artifact=str(args.out_json) if args.out_json else "",
            )
        print(json.dumps(res, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
