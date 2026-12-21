"""Strict-FP32 unified GPU/CPU inference harness for Track v3 models (Ranker v3, FLARE v3, GLACIER v3).

Runs identically on Colab L4 GPU or local CPU over `(candidates.parquet, spectra.parquet)` and matches
production `pipeline/isomer_rank/contrastive.py`, `pipeline/flare/scorer.py`, and
`pipeline/isomer_rank/simulated.py` 100% bit-for-bit:
  - Strict FP32 (`allow_tf32=False`, `autocast(enabled=False)`).
  - HARD CASMI LOCK: refuses any dataset containing `"casmi"` or outside `DEV_DATASETS` unless
    `--allow-external` is explicitly passed AND `--dev-locked <dev_locked_v3.json>` passes
    cryptographic SHA-256 verification.
  - `--ranker TAG=PATH` (repeatable): computes `HybridWorkers` (or `Workers`) features ONCE across
    all ranker checkpoints, outputting per-checkpoint cosines under `formate_equal` (`cos_{tag}_fe`),
    `multi_adduct` (`cos_{tag}_ma`), and `legacy` (`cos_{tag}_legacy`) plus checkpoint calibration
    metadata and within-molecule stds.
  - `--flare TAG=PATH` (repeatable): supports BOTH molecule-conditioned FLARE v3
    (`condition_molecule=True`) and unconditioned FLARE v1/v2 (`condition_molecule=False`),
    computing compact graphs ONCE across all FLARE checkpoints and pooling `score` (`combined`)
    and `maxsim` under `legacy`, `formate_equal` (`fe`), and `multi_adduct` (`ma`).
  - `--glacier-pos TAG=PATH` & `--glacier-neg TAG=PATH` (repeatable): uses exact production
    `simulated.query_spectra_routed` + `simulated.simulate_missing_multi` + `simulated.routed_cosines`
    (`instrument="timsTOF"`, `energy_match=True`, `null_energy="merge204060"`, `metric="hybrid"`,
    `entropy_weight=0.5`), auto-detecting `timstof.checkpoint_capabilities`, simulating each unique
    `(smiles, adduct, energy)` ONCE per checkpoint, scoring BOTH `pos_mode="adduct_energy"` and
    `pos_mode="mh"` for pos checkpoints and BOTH `neg_null_energy="inherit"` and `"35ev"` for neg
    checkpoints, and storing exact comparable spectrum counts (`*_n`) so ANY `(pos_ckpt, neg_ckpt)`
    pair reproduces exact dual-mode `simulated.candidate_routed_similarity` to `< 1e-12`!
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping

_THIS = Path(__file__).resolve()
for _cand in (
    _THIS.parents[4] if len(_THIS.parents) >= 5 else None,
    _THIS.parents[1] if len(_THIS.parents) >= 2 else None,
    Path("/content/work"),
):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.flare.graph_data import (  # noqa: E402
    collate_compact_graphs,
    move_graph_batch,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.flare.scorer import (  # noqa: E402
    _build_spectrum_conditions,
    _collect_needed_mol_cond_pairs,
    _encode_conditioned_molecules_on_model,
    _move_spec_batch,
    featurize_unique_smiles,
)
from pipeline.glacier import timstof  # noqa: E402
from pipeline.isomer_rank import contrastive, simulated, spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    INSTRUMENT_OVERRIDE_SLUGS,
    SLUG_TO_INSTRUMENT_OVERRIDE,
    VALID_INSTRUMENT_OVERRIDES,
    apply_instrument_override,
    query_batch,
    validate_instrument_override,
)

DEV_DATASETS: frozenset[str] = frozenset({
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
})
EXTERNAL_DATASETS: frozenset[str] = frozenset({"casmi2022_transfer", "casmi2017"})
DEV_LOCKED_FORMAT = "dev_locked_v3/v1"
NA_K_ADDUCTS: frozenset[str] = frozenset({"[M+Na]+", "[M+K]+"})

PRESET_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("legacy", "legacy"),
    ("formate_equal", "fe"),
    ("multi_adduct", "ma"),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _free_mem() -> None:
    """Force Python GC and release cached CUDA allocations between checkpoints/families."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_extra_inst_overrides(
    raw: str | list[str] | tuple[str, ...] | None,
    *,
    base_override: str | None = None,
) -> list[str]:
    """Parse and validate a comma-separated list or sequence of extra instrument overrides (excluding `base_override`)."""
    base_ov = validate_instrument_override(base_override)
    if raw is None:
        return []
    items: list[str] = []
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    else:
        for entry in raw:
            if entry is None:
                continue
            items.extend(x.strip() for x in str(entry).split(",") if x.strip())
    out: list[str] = []
    for item in items:
        ov = validate_instrument_override(item)
        if ov is None or ov == base_ov or ov in out:
            continue
        out.append(ov)
    return out


def parse_tag_paths(items: list[str] | None, flag: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for raw in items or ():
        tag, sep, p_str = raw.partition("=")
        tag = tag.strip()
        p_str = p_str.strip()
        if not sep or not tag or not p_str:
            raise ValueError(f"{flag} expects TAG=/path/to/ckpt.pt, got {raw!r}")
        if not all(ch.isalnum() or ch in ("_", "-") for ch in tag):
            raise ValueError(f"{flag} tag {tag!r} must contain only alphanumeric, '_', or '-' characters")
        if tag in out:
            raise ValueError(f"Duplicate tag {tag!r} passed to {flag}")
        out[tag] = Path(p_str)
    return out


# ---------------------------------------------------------------------------------------------------
# Hard CASMI Lock & Cryptographic `dev_locked_v3.json` Verifier (shared across all v3_eval scripts)
# ---------------------------------------------------------------------------------------------------

def _inspect_flare_ckpt_strip_stereo(ckpt_path: Path) -> bool:
    """Inspect a FLARE `.pt` checkpoint's `strip_stereo` metadata on CPU (`weights_only=True`)."""
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: failed to inspect FLARE checkpoint {ckpt_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: FLARE checkpoint {ckpt_path} payload is not a dict"
        )
    cfg = payload.get("config") or {}
    top_ss = payload.get("strip_stereo")
    cfg_ss = cfg.get("strip_stereo") if isinstance(cfg, dict) else None
    if top_ss is not None and cfg_ss is not None and bool(top_ss) != bool(cfg_ss):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: FLARE checkpoint {ckpt_path} has conflicting strip_stereo metadata "
            f"({top_ss!r} vs config {cfg_ss!r})"
        )
    return bool(top_ss) if top_ss is not None else bool(cfg_ss or False)


VALID_RANKER_COMBINE_MODES: tuple[str, ...] = ("mean", "zscore_mean", "calibrated_mean")
ICEBERG_REQUIRED_SETTINGS_KEYS: tuple[str, ...] = (
    "iceberg_instrument",
    "iceberg_metric",
    "iceberg_entropy_weight",
    "iceberg_energy_match",
    "iceberg_null_energy",
    "iceberg_max_nodes",
)


def validate_iceberg_spec(arr_id: str, ice_raw: Any) -> dict[str, Any]:
    """Validate a required arrangement `iceberg` spec dict; raise RuntimeError on any missing/malformed field."""
    if not isinstance(ice_raw, Mapping):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} requires a complete 'iceberg' dict when "
            f"iceberg_backfill is enabled (got {type(ice_raw).__name__})"
        )
    cp = ice_raw.get("checkpoint")
    if not isinstance(cp, str) or not cp.strip():
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} has iceberg_backfill enabled but missing "
            f"non-empty iceberg 'checkpoint' (got {cp!r})"
        )
    sha_s = str(ice_raw.get("sha256") or "").strip().lower()
    if len(sha_s) != 64 or any(c not in "0123456789abcdef" for c in sha_s):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} has iceberg_backfill enabled but invalid "
            f"64-hex iceberg 'sha256' (got {ice_raw.get('sha256')!r})"
        )
    missing = [
        k for k in ICEBERG_REQUIRED_SETTINGS_KEYS
        if k not in ice_raw or ice_raw[k] is None or (isinstance(ice_raw[k], str) and not ice_raw[k].strip())
    ]
    if missing:
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} has iceberg_backfill enabled but iceberg dict "
            f"is missing required setting(s): {missing}"
        )
    if not isinstance(ice_raw["iceberg_energy_match"], bool):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} iceberg_energy_match must be bool, "
            f"got {ice_raw['iceberg_energy_match']!r}"
        )
    if (
        isinstance(ice_raw["iceberg_max_nodes"], bool)
        or not isinstance(ice_raw["iceberg_max_nodes"], int)
        or ice_raw["iceberg_max_nodes"] <= 0
    ):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} iceberg_max_nodes must be positive int, "
            f"got {ice_raw['iceberg_max_nodes']!r}"
        )
    if (
        isinstance(ice_raw["iceberg_entropy_weight"], bool)
        or not isinstance(ice_raw["iceberg_entropy_weight"], (int, float))
        or not np.isfinite(float(ice_raw["iceberg_entropy_weight"]))
    ):
        raise RuntimeError(
            f"STRICT DEPLOYABILITY LOCK: arrangement {arr_id!r} iceberg_entropy_weight must be finite numeric, "
            f"got {ice_raw['iceberg_entropy_weight']!r}"
        )
    return dict(ice_raw)


def verify_dev_locked_v3(
    dev_locked_path: str | Path,
    *,
    verify_files_on_disk: bool = True,
    requested_checkpoints: Mapping[str, Path] | list[Path] | None = None,
) -> dict[str, Any]:
    """Cryptographically verify `dev_locked_v3.json` before any external CASMI read or inference.

    Checks:
      1. File exists and parses as JSON with `format_version == "dev_locked_v3/v1"`.
      2. `strict_dev_folds_0_4_only is True` and `casmi_read is False`.
      3. `arrangements` is a non-empty list (1..3 locked arrangements).
      4. `locked_checkpoint_sha256s` is a non-empty dict of valid 64-hex SHA-256 digests.
      5. When `verify_files_on_disk=True`: EVERY combiner JSON and EVERY checkpoint file referenced in
         `locked_checkpoint_sha256s` and each arrangement exists on disk and matches its SHA-256 digest.
      6. When `requested_checkpoints` is provided (e.g. remote Colab inference): EVERY requested checkpoint
         file's SHA-256 MUST appear in the locked SHA-256 allowlist from `dev_locked_v3.json`.
    """
    p = Path(dev_locked_path)
    if not p.is_file():
        raise RuntimeError(f"STRICT CASMI LOCK: missing dev_locked_v3.json ({p}); run dev folds 0-4 lock first!")
    try:
        locked = json.loads(p.read_text())
    except Exception as exc:
        raise RuntimeError(f"STRICT CASMI LOCK: invalid JSON in {p}: {exc}") from exc
    if not isinstance(locked, dict):
        raise RuntimeError(f"STRICT CASMI LOCK: {p} must contain a JSON object")
    if locked.get("format_version") != DEV_LOCKED_FORMAT:
        raise RuntimeError(
            f"STRICT CASMI LOCK: unexpected format_version {locked.get('format_version')!r} in {p} "
            f"(expected {DEV_LOCKED_FORMAT!r})"
        )
    if locked.get("strict_dev_folds_0_4_only") is not True or locked.get("casmi_read") is not False:
        raise RuntimeError(
            f"STRICT CASMI LOCK: invalid lock flags in {p}: must have strict_dev_folds_0_4_only=True and casmi_read=False"
        )
    arrangements = locked.get("arrangements")
    if not isinstance(arrangements, list) or not (1 <= len(arrangements) <= 3):
        raise RuntimeError(
            f"STRICT CASMI LOCK: {p} must lock 1..3 arrangements, got {type(arrangements).__name__} len="
            f"{len(arrangements) if isinstance(arrangements, list) else 'n/a'}"
        )
    locked_ckpts = locked.get("locked_checkpoint_sha256s")
    if not isinstance(locked_ckpts, dict) or not locked_ckpts:
        raise RuntimeError(f"STRICT CASMI LOCK: {p} missing non-empty 'locked_checkpoint_sha256s'")

    allowed_shas: set[str] = set()
    locked_ckpt_by_path: dict[str, str] = {}
    flare_ckpt_ss_cache: dict[tuple[str, str], bool] = {}
    for ck_path_s, exp_sha in locked_ckpts.items():
        sha_s = str(exp_sha or "").strip().lower()
        if len(sha_s) != 64 or any(c not in "0123456789abcdef" for c in sha_s):
            raise RuntimeError(f"STRICT CASMI LOCK: malformed SHA-256 {exp_sha!r} for {ck_path_s!r} in {p}")
        allowed_shas.add(sha_s)
        locked_ckpt_by_path[str(ck_path_s)] = sha_s
        locked_ckpt_by_path[str(Path(str(ck_path_s)).resolve())] = sha_s
        if verify_files_on_disk:
            cp = Path(str(ck_path_s))
            if not cp.is_file():
                raise RuntimeError(f"STRICT CASMI LOCK: locked checkpoint missing on disk: {cp}")
            got = file_sha256(cp)
            if got != sha_s:
                raise RuntimeError(f"STRICT CASMI LOCK: SHA-256 mismatch for locked checkpoint {cp}: {got} != {sha_s}")

    for idx, arr in enumerate(arrangements):
        if not isinstance(arr, dict) or not arr.get("id"):
            raise RuntimeError(f"STRICT CASMI LOCK: arrangement[{idx}] missing valid 'id' in {p}")
        comb_p_s = arr.get("combiner_path")
        comb_sha = str(arr.get("combiner_sha256") or "").strip().lower()
        if not comb_p_s or len(comb_sha) != 64:
            raise RuntimeError(
                f"STRICT CASMI LOCK: arrangement {arr['id']!r} missing valid combiner_path/combiner_sha256 in {p}"
            )
        comb_cfg_loaded = None
        if verify_files_on_disk:
            comb_p = Path(str(comb_p_s))
            comb_cfg_loaded, _ = scv2.load_config(comb_p, expected_sha256=comb_sha)

        # Also check every checkpoint entry referenced inside the arrangement AND enforce production deployability:
        #   - Blocker 1: FLARE slots subset of {'flare_v1', 'flare_v2'}, EVERY slot has EXACTLY 1 checkpoint.
        #   - Blocker 2: Uniform ranker adduct preset across EVERY checkpoint in the arrangement.
        #   - Warning W3: Unambiguous GLACIER neg_mode + neg_null_energy schema.
        arr_ckpt_pairs: list[tuple[str, str | None, str | None]] = []
        rk = arr.get("ranker") or {}
        rk_ckpts = rk.get("checkpoints") or []
        rk_preset = rk.get("preset")
        rk_inst = rk.get("instrument_override")
        if rk_inst is not None and rk_inst not in VALID_INSTRUMENT_OVERRIDES:
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} ranker instrument_override invalid: {rk_inst!r}"
            )
        if rk_ckpts:
            if rk_preset not in ("fe", "ma", "legacy"):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} ranker missing valid uniform preset "
                    f"(got {rk_preset!r}, expected 'fe'|'ma'|'legacy')"
                )
            rk_cmode = rk.get("combine_mode")
            if rk_cmode not in VALID_RANKER_COMBINE_MODES:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} ranker missing valid combine_mode "
                    f"(got {rk_cmode!r}, expected {'|'.join(repr(m) for m in VALID_RANKER_COMBINE_MODES)})"
                )
            for item in rk_ckpts:
                ck_preset = item.get("preset")
                if ck_preset is not None and ck_preset != rk_preset:
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} mixes ranker presets "
                        f"(checkpoint {item.get('tag')!r} has preset={ck_preset!r} != ensemble preset={rk_preset!r}); "
                        "production scorers.checkpoint_mean applies one uniform adduct_weights preset to all ranker checkpoints"
                    )
                if "instrument_override" in item and item["instrument_override"] != rk_inst:
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} mixes ranker instrument_override "
                        f"(checkpoint {item.get('tag')!r} has {item['instrument_override']!r} != ensemble {rk_inst!r}); "
                        "production scorers.checkpoint_mean applies one uniform ranker_instrument_override"
                    )
                arr_ckpt_pairs.append(("ranker", item.get("path"), item.get("sha256")))

        gl = arr.get("glacier") or {}
        if gl.get("pos_checkpoint"):
            if not isinstance(gl.get("pos_tag"), str) or not gl["pos_tag"].strip():
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} glacier missing non-empty pos_tag "
                    f"for pos_checkpoint (got {gl.get('pos_tag')!r})"
                )
            arr_ckpt_pairs.append(("glacier_pos", gl.get("pos_checkpoint"), gl.get("pos_sha256")))
        if gl.get("neg_checkpoint"):
            if not isinstance(gl.get("neg_tag"), str) or not gl["neg_tag"].strip():
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} glacier missing non-empty neg_tag "
                    f"for neg_checkpoint (got {gl.get('neg_tag')!r})"
                )
            if "neg_null_energy" not in gl or gl.get("neg_null_energy") not in ("inherit", "35ev"):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} glacier missing unambiguous "
                    f"neg_null_energy in ('inherit', '35ev') (got {gl.get('neg_null_energy')!r})"
                )
            if gl.get("neg_mode") not in ("adduct_energy", "mh"):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} glacier neg_mode must be "
                    f"'adduct_energy' or 'mh' (got {gl.get('neg_mode')!r}; put 'inherit'|'35ev' in neg_null_energy)"
                )
            arr_ckpt_pairs.append(("glacier_neg", gl.get("neg_checkpoint"), gl.get("neg_sha256")))

        fl = arr.get("flare") or {}
        fl_slots = fl.get("slots") or {}
        if fl_slots:
            bad_slots = sorted(set(fl_slots.keys()) - {"flare_v1", "flare_v2"})
            if bad_slots:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} has unsupported FLARE slot(s) {bad_slots}; "
                    "production stage.py supports only {'flare_v1', 'flare_v2'}"
                )
            fl_mode = fl.get("flare_mode") or fl.get("mode")
            if fl_mode not in ("combined", "maxsim"):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE mode must be 'combined'|'maxsim', got {fl_mode!r}"
                )
            fl_ss = fl.get("strip_stereo")
            if fl_ss is not None and not isinstance(fl_ss, bool):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE strip_stereo must be bool, got {fl_ss!r}"
                )
            fl_inst = fl.get("instrument_override")
            if fl_inst is not None and fl_inst not in VALID_INSTRUMENT_OVERRIDES:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE instrument_override invalid: {fl_inst!r}"
                )
        slot_ss_seen: set[bool] = set()
        slot_true_all_native = True
        slot_inst_seen: set[str | None] = set()
        flare_slot_checks: list[tuple[str, str | None, str | None, bool, bool, bool]] = []
        for slot_name, slot_info in fl_slots.items():
            if not isinstance(slot_info, dict):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} must be a dict"
                )
            slot_ckpts = slot_info.get("checkpoints") or []
            if len(slot_ckpts) != 1:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} has "
                    f"{len(slot_ckpts)} checkpoint(s); production stage.py requires EXACTLY 1 checkpoint per FLARE slot"
                )
            slot_scales = slot_info.get("scales")
            if slot_scales is not None and len(slot_scales) != 1:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} scales length "
                    f"{len(slot_scales)} != 1"
                )
            if "ckpt_strip_stereo" in slot_info and not isinstance(slot_info["ckpt_strip_stereo"], bool):
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} "
                    f"ckpt_strip_stereo must be bool, got {slot_info['ckpt_strip_stereo']!r}"
                )
            has_native_ss = "ckpt_strip_stereo" in slot_info
            native_ss = bool(slot_info.get("ckpt_strip_stereo", False))
            if "strip_stereo" in slot_info:
                if not isinstance(slot_info["strip_stereo"], bool):
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} "
                        f"strip_stereo must be bool, got {slot_info['strip_stereo']!r}"
                    )
                s_ss = slot_info["strip_stereo"]
                slot_ss_seen.add(s_ss)
                if s_ss and not native_ss:
                    slot_true_all_native = False
                if has_native_ss:
                    exp_eff_ss = native_ss or bool(fl_ss)
                    if s_ss != exp_eff_ss:
                        raise RuntimeError(
                            f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} strip_stereo "
                            f"({s_ss!r}) != native_or_override ({exp_eff_ss!r}; ckpt_strip_stereo={native_ss!r}, "
                            f"arrangement strip_stereo={fl_ss!r})"
                        )
                elif s_ss != bool(fl_ss):
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} strip_stereo "
                        f"({s_ss!r}) != arrangement strip_stereo ({bool(fl_ss)!r})"
                    )
            eff_slot_ss = bool(slot_info.get("strip_stereo", native_ss or bool(fl_ss)))
            if "instrument_override" in slot_info:
                s_inst = slot_info["instrument_override"]
                if s_inst is not None and s_inst not in VALID_INSTRUMENT_OVERRIDES:
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} "
                        f"instrument_override invalid: {s_inst!r}"
                    )
                slot_inst_seen.add(s_inst)
                if s_inst != fl.get("instrument_override"):
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} instrument_override "
                        f"({s_inst!r}) != arrangement instrument_override ({fl.get('instrument_override')!r})"
                    )
            for item in slot_ckpts:
                arr_ckpt_pairs.append((f"flare:{slot_name}", item.get("path"), item.get("sha256")))
                flare_slot_checks.append((slot_name, item.get("path"), item.get("sha256"), has_native_ss, native_ss, eff_slot_ss))
        if len(slot_ss_seen) > 1 and (bool(fl_ss) or not slot_true_all_native):
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} mixes strip_stereo across FLARE slots: "
                f"{sorted(slot_ss_seen)} without native per-checkpoint ckpt_strip_stereo=True"
            )
        if len(slot_inst_seen) > 1:
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} mixes instrument_override across FLARE slots: {slot_inst_seen!r}"
            )

        ice_bf = arr.get("iceberg_backfill")
        if ice_bf is not None and not isinstance(ice_bf, bool):
            raise RuntimeError(f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} iceberg_backfill must be bool, got {ice_bf!r}")
        ice_raw = arr.get("iceberg")
        if ice_raw is not None and not isinstance(ice_raw, dict):
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} iceberg must be a dict or None, got {type(ice_raw).__name__}"
            )
        ice = ice_raw or {}
        if ice_bf is False and ice.get("checkpoint"):
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} has iceberg_backfill=False but still specifies an iceberg checkpoint"
            )
        if comb_cfg_loaded is not None and ice_bf is not None:
            cfg_ice = bool(comb_cfg_loaded.get("iceberg_backfill_into_glacier", True))
            if cfg_ice != ice_bf:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} iceberg_backfill={ice_bf!r} "
                    f"!= combiner config iceberg_backfill_into_glacier={cfg_ice!r}"
                )
        need_ice = bool(ice_bf is True) or (
            comb_cfg_loaded is not None and bool(comb_cfg_loaded.get("iceberg_backfill_into_glacier", False))
        )
        if need_ice:
            ice_valid = validate_iceberg_spec(str(arr["id"]), ice_raw)
            ice_cp_s = str(ice_valid["checkpoint"])
            ice_sha_s = str(ice_valid["sha256"]).strip().lower()
            reg_sha = locked_ckpt_by_path.get(str(Path(ice_cp_s).resolve())) or locked_ckpt_by_path.get(ice_cp_s)
            if reg_sha != ice_sha_s:
                raise RuntimeError(
                    f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} iceberg checkpoint {ice_cp_s!r} "
                    f"(sha256={ice_sha_s[:12]}...) is not registered with matching SHA-256 in locked_checkpoint_sha256s"
                )
            arr_ckpt_pairs.append(("iceberg", ice_cp_s, ice_sha_s))
        elif ice.get("checkpoint"):
            arr_ckpt_pairs.append(("iceberg", ice.get("checkpoint"), ice.get("sha256")))

        for kind, cp_s, exp_s in arr_ckpt_pairs:
            if not cp_s or not exp_s:
                raise RuntimeError(
                    f"STRICT CASMI LOCK: arrangement {arr['id']!r} has incomplete {kind} checkpoint record"
                )
            es = str(exp_s).strip().lower()
            if len(es) != 64 or any(c not in "0123456789abcdef" for c in es):
                raise RuntimeError(
                    f"STRICT CASMI LOCK: arrangement {arr['id']!r} has malformed {kind} SHA-256 {exp_s!r}"
                )
            allowed_shas.add(es)
            if verify_files_on_disk:
                cp = Path(str(cp_s))
                if not cp.is_file():
                    raise RuntimeError(f"STRICT CASMI LOCK: arrangement {arr['id']!r} {kind} checkpoint missing: {cp}")
                got = file_sha256(cp)
                if got != es:
                    raise RuntimeError(
                        f"STRICT CASMI LOCK: arrangement {arr['id']!r} {kind} SHA-256 mismatch for {cp}: {got} != {es}"
                    )

        if verify_files_on_disk:
            for slot_name, cp_s, exp_s, has_native_ss, native_ss, eff_slot_ss in flare_slot_checks:
                cp = Path(str(cp_s))
                cache_k = (str(cp.resolve()), str(exp_s).strip().lower())
                if cache_k not in flare_ckpt_ss_cache:
                    flare_ckpt_ss_cache[cache_k] = _inspect_flare_ckpt_strip_stereo(cp)
                disk_ss = flare_ckpt_ss_cache[cache_k]
                if has_native_ss and disk_ss != native_ss:
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} "
                        f"ckpt_strip_stereo={native_ss!r} != checkpoint {cp.name} strip_stereo={disk_ss!r}"
                    )
                disk_eff_ss = disk_ss or bool(fl_ss)
                if disk_eff_ss != eff_slot_ss:
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr['id']!r} FLARE slot {slot_name!r} "
                        f"effective strip_stereo={eff_slot_ss!r} != runtime checkpoint_or_override={disk_eff_ss!r} "
                        f"(checkpoint {cp.name} strip_stereo={disk_ss!r}, arrangement strip_stereo={bool(fl_ss)!r})"
                    )

    if requested_checkpoints is not None:
        paths = list(requested_checkpoints.values()) if isinstance(requested_checkpoints, Mapping) else list(requested_checkpoints)
        for cp in paths:
            cp = Path(cp)
            if not cp.is_file():
                raise FileNotFoundError(f"Requested checkpoint does not exist: {cp}")
            got = file_sha256(cp)
            if got not in allowed_shas:
                raise RuntimeError(
                    f"STRICT CASMI LOCK: requested checkpoint {cp} (sha256={got[:12]}...) is NOT in verified {p}"
                )
    return locked


def assert_inference_casmi_lock(
    datasets: set[str] | list[str] | tuple[str, ...],
    *,
    allow_external: bool = False,
    dev_locked_path: str | Path | None = None,
    verify_files_on_disk: bool = True,
    requested_checkpoints: Mapping[str, Path] | list[Path] | None = None,
) -> dict[str, Any] | None:
    """Enforce hard CASMI lock for inference bundles.

    - Without `allow_external=True`: refuses any dataset containing `'casmi'` or outside `DEV_DATASETS`.
    - With `allow_external=True`: requires valid `dev_locked_path` passing `verify_dev_locked_v3(...)`.
    """
    ds_set = {str(d) for d in datasets}
    non_dev = sorted(d for d in ds_set if d not in DEV_DATASETS or "casmi" in d.lower())
    if not allow_external:
        if non_dev:
            raise RuntimeError(
                f"STRICT CASMI LOCK: refusing to infer on non-dev dataset(s) {non_dev} "
                "without --allow-external AND verified --dev-locked dev_locked_v3.json"
            )
        return None
    if dev_locked_path is None or not str(dev_locked_path).strip():
        raise RuntimeError(
            "STRICT CASMI LOCK: --allow-external requires --dev-locked <dev_locked_v3.json>"
        )
    return verify_dev_locked_v3(
        dev_locked_path,
        verify_files_on_disk=verify_files_on_disk,
        requested_checkpoints=requested_checkpoints,
    )


# ---------------------------------------------------------------------------------------------------
# Exact GLACIER dual-mode composition helper (verified < 1e-12 vs simulated.candidate_routed_similarity)
# ---------------------------------------------------------------------------------------------------

def compose_glacier_pos_neg(
    g_pos: np.ndarray | None,
    n_pos: np.ndarray | None,
    g_neg: np.ndarray | None,
    n_neg: np.ndarray | None,
) -> np.ndarray:
    """Reproduce exact `simulated.candidate_routed_similarity` for ANY `(pos_ckpt, neg_ckpt)` pair.

    Because `candidate_routed_similarity` returns `mean(vals)` across all `n_pos` positive-family
    comparable spectra and all `n_neg` negative-family comparable spectra (`pos_scale = 1.0`):
      - `n_pos > 0 and n_neg > 0`: `(n_pos * g_pos + n_neg * g_neg) / (n_pos + n_neg)`
      - `n_pos > 0 and n_neg == 0`: `g_pos`
      - `n_pos == 0 and n_neg > 0`: `g_neg`
      - `n_pos == 0 and n_neg == 0`: `NaN`
    """
    if g_pos is None and g_neg is None:
        raise ValueError("At least one of g_pos or g_neg must be provided")
    n_rows = len(g_pos) if g_pos is not None else len(g_neg)  # type: ignore[arg-type]
    gp = np.full(n_rows, np.nan, dtype=np.float64) if g_pos is None else np.asarray(g_pos, dtype=np.float64)
    np_arr = np.zeros(n_rows, dtype=np.float64) if n_pos is None else np.asarray(n_pos, dtype=np.float64)
    gn = np.full(n_rows, np.nan, dtype=np.float64) if g_neg is None else np.asarray(g_neg, dtype=np.float64)
    nn_arr = np.zeros(n_rows, dtype=np.float64) if n_neg is None else np.asarray(n_neg, dtype=np.float64)

    p_ok = (np_arr > 0.0) & np.isfinite(gp)
    n_ok = (nn_arr > 0.0) & np.isfinite(gn)
    both = p_ok & n_ok
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if both.any():
        out[both] = (np_arr[both] * gp[both] + nn_arr[both] * gn[both]) / (np_arr[both] + nn_arr[both])
    only_p = p_ok & (~n_ok)
    if only_p.any():
        out[only_p] = gp[only_p]
    only_n = (~p_ok) & n_ok
    if only_n.any():
        out[only_n] = gn[only_n]
    return out


# ---------------------------------------------------------------------------------------------------
# Spectra preparation matching `stage.read_spectra(..., ranker_columns=True)` bit-for-bit
# ---------------------------------------------------------------------------------------------------

def _usable_precursor(p: Any) -> bool:
    try:
        x = float(p)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(x) and x > 0.0)


def _prepare_ranker_spectra(spec_df: pd.DataFrame, dm_to_id: dict[str, int]) -> dict[str, Any]:
    """Convert `(dataset, molecule_id)` spectra DataFrame into exact `stage.read_spectra(..., ranker_columns=True)` dict."""
    has_inst = "instrument_type" in spec_df.columns
    has_ce = "collision_energy_ev" in spec_df.columns
    dm_keys = (spec_df["dataset"].astype(str) + "::" + spec_df["molecule_id"].astype(str)).tolist()
    adducts_raw = spec_df["adduct"].tolist()
    precs_raw = spec_df["precursor_mz"].tolist()
    mzs_raw = spec_df["ms2_mzs"].tolist()
    its_raw = spec_df["ms2_normalized_intensities"].tolist()
    insts_raw = spec_df["instrument_type"].tolist() if has_inst else [None] * len(spec_df)
    ces_raw = spec_df["collision_energy_ev"].tolist() if has_ce else [None] * len(spec_df)

    mol_list: list[int] = []
    ad_list: list[str] = []
    mzs_list: list[np.ndarray] = []
    its_list: list[np.ndarray] = []
    prec_list: list[Any] = []
    inst_list: list[Any] = []
    ener_list: list[Any] = []
    counts = {"rows": len(spec_df), "unknown_adduct": 0, "no_usable_precursor": 0, "empty": 0, "dropped_peaks": 0, "sorted_here": 0}

    for dm, a_raw, p_val, mz_v, it_v, ins_v, en_v in zip(
        dm_keys, adducts_raw, precs_raw, mzs_raw, its_raw, insts_raw, ces_raw
    ):
        if dm not in dm_to_id:
            continue
        a = norm_adduct(a_raw)
        if a not in ADDUCTS:
            counts["unknown_adduct"] += 1
            continue
        if not _usable_precursor(p_val):
            counts["no_usable_precursor"] += 1
            continue
        mz = np.asarray(mz_v if mz_v is not None else [], dtype=np.float64)
        it = np.asarray(it_v if it_v is not None else [], dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
        if not ok.all():
            counts["dropped_peaks"] += int((~ok).sum())
            mz, it = mz[ok], it[ok]
        if len(mz) > 1 and (np.diff(mz) < 0).any():
            o = np.argsort(mz, kind="stable")
            mz, it = mz[o], it[o]
            counts["sorted_here"] += 1
        if len(mz) == 0:
            counts["empty"] += 1
        mol_list.append(dm_to_id[dm])
        ad_list.append(a)
        mzs_list.append(mz)
        its_list.append(it)
        prec_list.append(p_val)
        inst_list.append(ins_v)
        ener_list.append(en_v)

    lens = np.array([len(x) for x in mzs_list], dtype=np.int64)
    return {
        "mol": np.array(mol_list, dtype=np.int64),
        "adduct": ad_list,
        "off": np.r_[0, np.cumsum(lens)].astype(np.int64),
        "mz": np.concatenate(mzs_list) if mzs_list else np.zeros(0, dtype=np.float64),
        "it": np.concatenate(its_list) if its_list else np.zeros(0, dtype=np.float64),
        "precursor": prec_list,
        "precursor_mz": np.array([float(p) for p in prec_list], dtype=np.float64),
        "instrument": inst_list,
        "energies": ener_list,
        "counts": counts,
    }


def _array_health_stats(
    vals: np.ndarray,
    mol_arr: np.ndarray,
    n_mol: int,
    active_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if active_mask is not None:
        arr = arr[active_mask]
        m = mol_arr[active_mask]
    else:
        m = mol_arr
    n = int(len(arr))
    n_inf = int(np.isinf(arr).sum())
    if n_inf > 0:
        raise RuntimeError(f"Non-finite +/-Inf values detected in inference output: {n_inf}")
    n_nan = int(np.isnan(arr).sum())
    fin = np.isfinite(arr)
    w_std = scv2.mean_within_mol_std(arr, m, n_mol) if fin.any() else float("nan")
    return {
        "n_checked": n,
        "n_finite": int(fin.sum()),
        "n_nan": n_nan,
        "nan_rate": round(n_nan / max(n, 1), 6),
        "n_inf": 0,
        "global_mean": round(float(np.mean(arr[fin])), 6) if fin.any() else None,
        "global_std": round(float(np.std(arr[fin])), 6) if fin.any() else None,
        "within_mol_std": round(float(w_std), 6) if np.isfinite(w_std) else None,
    }


# ---------------------------------------------------------------------------------------------------
# 1. Ranker v3 Inference (shared HybridWorkers/Workers + exact contrastive.weighted_mean for fe & ma)
# ---------------------------------------------------------------------------------------------------

def infer_rankers(
    cand_df: pd.DataFrame,
    row_mol: np.ndarray,
    n_mol: int,
    ranker_spectra: dict[str, Any],
    ranker_ckpts: dict[str, Path],
    out_dir: Path,
    *,
    device_str: str = "auto",
    workers: int = 8,
    threads: int | None = None,
    keys_per_chunk: int = contrastive.KEYS_PER_CHUNK,
    instrument_override: str | None = None,
    also_inst_overrides: list[str] | tuple[str, ...] | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Score 1+ Ranker checkpoints in one shared fingerprint/hybrid-feature pass under `fe`, `ma`, and `legacy`.

    Supports `instrument_override` (base `cos_{tag}_{suf}` columns) AND `also_inst_overrides` (e.g.
    `"timsTOF->QTOF,timsTOF->unknown"`), emitting extra `cos_{tag}_inst_{slug}_{suf}` columns in the SAME
    shared fingerprint/structure pass with zero extra RDKit or structure-encoder work.
    """
    from pipeline.isomer_rank.fingerprint import HybridWorkers, Workers

    t0 = time.monotonic()
    base_inst_ov = validate_instrument_override(instrument_override)
    extra_inst_ovs = parse_extra_inst_overrides(also_inst_overrides, base_override=base_inst_ov)
    inst_passes: list[tuple[str, str | None]] = [("", base_inst_ov)]
    for ov in extra_inst_ovs:
        inst_passes.append((f"inst_{INSTRUMENT_OVERRIDE_SLUGS[ov]}_", ov))

    tags = list(ranker_ckpts.keys())
    n_rows = len(cand_df)

    # Deduplicate by SMILES (exact same structure embedding per unique SMILES)
    smis_col = cand_df["smiles"].fillna("").astype(str).tolist()
    uniq_smis = sorted(set(smis_col))
    smi_to_code = {s: i for i, s in enumerate(uniq_smis)}
    key_codes = np.fromiter((smi_to_code[s] for s in smis_col), dtype=np.int64, count=n_rows)
    k_uniq = len(uniq_smis)

    smol = np.asarray(ranker_spectra["mol"], dtype=np.int64)
    has_peaks = np.diff(ranker_spectra["off"]) > 0
    order_s = np.argsort(smol, kind="stable")
    per_s = np.bincount(smol, minlength=n_mol)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mol)]
    w_by_preset = {
        pname: contrastive.adduct_weights(ranker_spectra["adduct"], pname)
        for pname, _ in PRESET_SUFFIXES
    }

    rankers: list[contrastive.Ranker] = []
    each: list[dict[str, Any]] = []
    meta_out: dict[str, Any] = {}
    col_meta_out: dict[str, dict[str, Any]] = {}
    q_inputs = contrastive.query_inputs(ranker_spectra)

    try:
        for tag in tags:
            ckpt_p = ranker_ckpts[tag]
            r = contrastive.Ranker(ckpt_p, threads=threads, device=device_str, log=log)
            rankers.append(r)
            ts = time.monotonic()
            q_by_pass: dict[str, np.ndarray] = {}
            used_by_pass: dict[str, list[np.ndarray]] = {}
            nonfinite_by_pass: dict[str, int] = {}
            outs_by_pass: dict[str, dict[str, np.ndarray]] = {}
            for infix, pass_ov in inst_passes:
                q = np.asarray(r.embed_spectra(*q_inputs, instrument_override=pass_ov), dtype=np.float32)
                finite = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, dtype=bool)
                if len(q) and not finite.any():
                    raise RuntimeError(
                        f"No query spectrum of {len(q):,} has a finite embedding under ranker {tag!r} (inst_ov={pass_ov!r})"
                    )
                q_by_pass[infix] = q
                used_by_pass[infix] = [contrastive.used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of]
                nonfinite_by_pass[infix] = int((~finite).sum())
                outs_by_pass[infix] = {suf: np.full(n_rows, np.nan, dtype=np.float64) for _, suf in PRESET_SUFFIXES}
            dt_spec = time.monotonic() - ts
            each.append({
                "tag": tag,
                "ranker": r,
                "q_by_pass": q_by_pass,
                "used_by_pass": used_by_pass,
                "outs_by_pass": outs_by_pass,
                "nonfinite_by_pass": nonfinite_by_pass,
                "timing": {"load_s": r.seconds_to_load, "embed_spectra_s": round(dt_spec, 2), "embed_structures_s": 0.0, "cosines_s": 0.0},
                "counts": {"spectra_nonfinite": nonfinite_by_pass[""], "no_fingerprint": 0, "struct_nonfinite": 0},
            })

        by_code = np.argsort(key_codes, kind="stable")
        code_start = np.searchsorted(key_codes[by_code], np.arange(k_uniq + 1))
        chunks = [(a, min(a + int(keys_per_chunk), k_uniq)) for a in range(0, k_uniq, int(keys_per_chunk))]

        # Partition checkpoints by native `r.strip_stereo` (exact parity with production contrastive.cosines_of_several)
        by_ss: dict[bool, list[dict[str, Any]]] = {}
        for e in each:
            by_ss.setdefault(bool(getattr(e["ranker"], "strip_stereo", False)), []).append(e)

        for ss_val, group in sorted(by_ss.items()):
            any_hybrid = any(getattr(e["ranker"], "structure_kind", "fingerprint") == "hybrid" for e in group)
            worker_cls = HybridWorkers if any_hybrid else Workers
            shared_fp_s = 0.0
            log(
                f"[infer_v3/ranker] {len(group)} ckpt(s) (strip_stereo={ss_val}, passes={[ov for _, ov in inst_passes]}), "
                f"{n_rows:,} rows, {k_uniq:,} unique SMILES in {len(chunks)} chunk(s) ({worker_cls.__name__}, {workers} workers)"
            )
            with worker_cls(max(1, int(workers)), strip_stereo=ss_val) as fp_pool:
                pending = fp_pool.submit(uniq_smis[chunks[0][0] : chunks[0][1]]) if chunks else None
                for ci, (a, b) in enumerate(chunks):
                    t_fp = time.monotonic()
                    fps = pending.get()
                    shared_fp_s += time.monotonic() - t_fp
                    if ci + 1 < len(chunks):
                        pending = fp_pool.submit(uniq_smis[chunks[ci + 1][0] : chunks[ci + 1][1]])

                    rows = by_code[code_start[a] : code_start[b]]
                    rows = rows[np.argsort(row_mol[rows], kind="stable")]
                    seg = np.flatnonzero(np.r_[True, row_mol[rows][1:] != row_mol[rows][:-1]]) if len(rows) else np.zeros(0, dtype=np.int64)

                    for e in group:
                        r = e["ranker"]
                        t_es = time.monotonic()
                        is_hyb = getattr(r, "structure_kind", "fingerprint") == "hybrid"
                        emb = np.empty((b - a, r.model.spectrum_encoder.d_model), dtype=np.float32)
                        for s0 in range(0, len(fps), contrastive.STRUCTURE_BATCH * 4):
                            s1 = min(s0 + contrastive.STRUCTURE_BATCH * 4, len(fps))
                            dense_blk = fps.dense(s0, s1) if (is_hyb or not any_hybrid) else fps.dense_r2(s0, s1)
                            emb[s0:s1] = r.embed_dense(dense_blk)
                        e["counts"]["struct_nonfinite"] += int((fps.ok & ~np.isfinite(emb).all(axis=1)).sum())
                        e["counts"]["no_fingerprint"] += int((~fps.ok).sum())
                        emb[~fps.ok] = np.nan
                        e["timing"]["embed_structures_s"] += time.monotonic() - t_es

                        t_c = time.monotonic()
                        for infix, _ in inst_passes:
                            q_r = e["q_by_pass"][infix]
                            used_r = e["used_by_pass"][infix]
                            outs_r = e["outs_by_pass"][infix]
                            for lo, hi in zip(seg, np.r_[seg[1:], len(rows)]):
                                rr = rows[lo:hi]
                                m = int(row_mol[rr[0]])
                                sp_m = spec_of[m]
                                if not len(sp_m):
                                    continue
                                use = used_r[m]
                                if not use.any():
                                    continue
                                sims_all = q_r[sp_m] @ emb[key_codes[rr] - a].T
                                sims_u = sims_all[use]
                                sp_u = sp_m[use]
                                for pname, suf in PRESET_SUFFIXES:
                                    outs_r[suf][rr] = contrastive.weighted_mean(sims_u, w_by_preset[pname][sp_u], capped=False)
                        e["timing"]["cosines_s"] += time.monotonic() - t_c
                        del emb
                    del fps, rows, seg
                    log(
                        f"  [ranker ss={ss_val}] chunk {ci + 1}/{len(chunks)} "
                        f"({b:,}/{k_uniq:,} SMILES, elapsed {time.monotonic() - t0:.1f}s)"
                    )
            for e in group:
                e["timing"]["shared_fingerprints_wait_s"] = round(shared_fp_s, 2)

        cols: dict[str, Any] = {
            "dataset": cand_df["dataset"].astype(str).to_numpy(),
            "molecule_id": cand_df["molecule_id"].astype(str).to_numpy(),
            "key": cand_df["key"].astype(str).to_numpy(),
            "orig_row": cand_df["orig_row"].to_numpy(np.int64),
        }
        while each:
            e = each.pop(0)
            tag = e["tag"]
            r = e["ranker"]
            read = np.array([u.any() for u in e["used_by_pass"][""]], dtype=bool)
            if n_rows and read[row_mol].any() and np.isnan(e["outs_by_pass"][""]["fe"][read[row_mol]]).all():
                raise RuntimeError(f"No candidate has a finite cosine under ranker {tag!r}")
            extra_stats: dict[str, dict[str, Any]] = {}
            for infix, pass_ov in inst_passes:
                outs_p = e["outs_by_pass"][infix]
                for _, suf in PRESET_SUFFIXES:
                    cname = f"cos_{tag}_{infix}{suf}"
                    cols[cname] = outs_p[suf].astype(np.float64)
                    col_meta_out[cname] = {
                        "tag": tag,
                        "instrument_override": pass_ov,
                        "preset": suf,
                    }
                if infix:
                    extra_stats[str(pass_ov)] = {
                        "slug": INSTRUMENT_OVERRIDE_SLUGS[str(pass_ov)],
                        "stats_fe": _array_health_stats(outs_p["fe"], row_mol, n_mol),
                        "stats_ma": _array_health_stats(outs_p["ma"], row_mol, n_mol),
                        "spectra_nonfinite": e["nonfinite_by_pass"][infix],
                    }

            cal = r.calibration or {}
            cal_std = cal.get("within_mol_std")
            if cal_std is None:
                cal_std = cal.get("cosine_std")
            cal_std_f = float(cal_std) if (cal_std is not None and np.isfinite(float(cal_std)) and float(cal_std) > 1e-6) else None
            st_fe = _array_health_stats(e["outs_by_pass"][""]["fe"], row_mol, n_mol)
            st_ma = _array_health_stats(e["outs_by_pass"][""]["ma"], row_mol, n_mol)
            e["timing"]["embed_structures_s"] = round(e["timing"]["embed_structures_s"], 2)
            e["timing"]["cosines_s"] = round(e["timing"]["cosines_s"], 2)
            e["timing"].setdefault("shared_fingerprints_wait_s", 0.0)
            entry_m: dict[str, Any] = {
                "path": str(ranker_ckpts[tag].resolve()),
                "sha256": r.sha256,
                "structure_kind": r.structure_kind,
                "attention_mask_mode": r.model.attention_mask_mode,
                "intensity_transform": r.intensity_transform,
                "strip_stereo": bool(getattr(r, "strip_stereo", False)),
                "use_simulated_inst_token": bool(getattr(r, "use_simulated_inst_token", False)),
                "instrument_vocab_size": int(getattr(r, "instrument_vocab_size", 7)),
                "instrument_override": base_inst_ov,
                "also_inst_overrides": list(extra_inst_ovs),
                "calibration": cal,
                "calibration_scale": round(1.0 / cal_std_f, 6) if cal_std_f is not None else None,
                "calibration_within_mol_std": cal_std_f,
                "within_mol_std_fe": st_fe["within_mol_std"],
                "within_mol_std_ma": st_ma["within_mol_std"],
                "stats_fe": st_fe,
                "stats_ma": st_ma,
                "counts": e["counts"],
                "timing_s": e["timing"],
            }
            if extra_stats:
                entry_m["extra_override_stats"] = extra_stats
            meta_out[tag] = entry_m
            del r, e
            _free_mem()
    finally:
        rankers.clear()
        each.clear()
        _free_mem()

    out_path = out_dir / "ranker_v3_scores.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(cols), preserve_index=False), out_path, compression="zstd")
    summary = {
        "parquet": str(out_path),
        "parquet_sha256": file_sha256(out_path),
        "rows": int(n_rows),
        "unique_smiles": int(k_uniq),
        "instrument_override": base_inst_ov,
        "also_inst_overrides": list(extra_inst_ovs),
        "override_slugs": {ov: INSTRUMENT_OVERRIDE_SLUGS[ov] for ov in extra_inst_ovs},
        "total_s": round(time.monotonic() - t0, 2),
        "checkpoints": meta_out,
        "column_metadata": col_meta_out,
    }
    log(f"[infer_v3/ranker] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {summary['total_s']}s")
    return out_path, summary


# ---------------------------------------------------------------------------------------------------
# 2. FLARE v3 Inference (shared compact graphs + conditioned & unconditioned + all 3 presets)
# ---------------------------------------------------------------------------------------------------

@torch.no_grad()
def infer_flares(
    cand_df: pd.DataFrame,
    row_mol: np.ndarray,
    n_mol: int,
    ranker_spectra: dict[str, Any],
    flare_ckpts: dict[str, Path],
    out_dir: Path,
    *,
    active_mask: np.ndarray | None = None,
    device: torch.device,
    strip_stereo: bool = False,
    instrument_override: str | None = None,
    also_unknown_inst: bool = False,
    also_inst_overrides: list[str] | tuple[str, ...] | str | None = None,
    spec_batch_size: int = 256,
    mol_batch_size: int = 256,
    chunk_smis: int = 32768,
    workers: int = 8,
) -> tuple[Path, dict[str, Any]]:
    """Score 1+ FLARE checkpoints (both `condition_molecule=True` v3 and unconditioned v1/v2) in ONE shared graph pass.

    Supports:
      - `strip_stereo=True`: strips stereochemistry (`Chem.RemoveStereochemistry` + stereo-free canonicalization)
        before compact graph featurization (exact 100% parity with `pipeline/flare/scorer.py`).
      - `instrument_override`: global or targeted (`timsTOF->QTOF`, `timsTOF->unknown`) query instrument override
        for BOTH spectrum encoder and `MoleculeConditioner`.
      - `also_unknown_inst=True`: in the SAME graph pass (zero extra RDKit/graph featurization), also scores
        `instrument="unknown"` into `flare_{tag}_unkinst_score_{preset}` and `flare_{tag}_unkinst_maxsim_{preset}`.
      - `also_inst_overrides`: extra comma-separated or list overrides (e.g. `timsTOF->QTOF,timsTOF->unknown`) scored
        in the SAME graph pass into `flare_{tag}_inst_{slug}_{score|maxsim}_{preset}` columns.
    """
    t0 = time.monotonic()
    eff_strip_stereo = bool(strip_stereo)
    base_inst_ov = validate_instrument_override(instrument_override)
    run_unk_pass = bool(also_unknown_inst) and (base_inst_ov != "unknown")
    extra_inst_ovs = [
        ov
        for ov in parse_extra_inst_overrides(also_inst_overrides, base_override=base_inst_ov)
        if not (ov == "unknown" and run_unk_pass)
    ]

    tags = list(flare_ckpts.keys())
    n_rows = len(cand_df)
    active_idx = np.arange(n_rows, dtype=np.int64) if active_mask is None else np.flatnonzero(active_mask)
    n_active = int(len(active_idx))
    s_mol = row_mol[active_idx]

    smis_all = cand_df["smiles"].fillna("").astype(str).tolist()
    smis_act = [smis_all[i] for i in active_idx.tolist()]
    uniq_smis = sorted(set(smis_act))
    smi_to_cid = {s: i for i, s in enumerate(uniq_smis)}
    row_cid = np.fromiter((smi_to_cid[s] for s in smis_act), dtype=np.int64, count=n_active) if n_active else np.zeros(0, dtype=np.int64)
    n_c = len(uniq_smis)

    # Filter spectra to molecules present in active rows (exact parity with flare/scorer.py)
    active_mols = set(int(x) for x in np.unique(s_mol).tolist()) if n_active else set()
    smol_all = np.asarray(ranker_spectra["mol"], dtype=np.int64)
    keep_spec_idx = np.array([i for i, m in enumerate(smol_all.tolist()) if m in active_mols], dtype=np.int64)
    n_spec = int(len(keep_spec_idx))

    all_mzs, all_its, all_precs, all_adducts, all_insts, all_energies = contrastive.query_inputs(ranker_spectra)
    mzs = [all_mzs[i] for i in keep_spec_idx]
    its = [all_its[i] for i in keep_spec_idx]
    precs = [all_precs[i] for i in keep_spec_idx]
    adducts = [all_adducts[i] for i in keep_spec_idx]
    raw_insts = [all_insts[i] for i in keep_spec_idx]
    base_insts = apply_instrument_override(raw_insts, base_inst_ov)
    energies = [all_energies[i] for i in keep_spec_idx]
    smol = smol_all[keep_spec_idx]
    has_peaks = np.array([len(m) > 0 for m in mzs], dtype=bool)
    w_by_preset = {pname: contrastive.adduct_weights(adducts, pname) for pname, _ in PRESET_SUFFIXES}

    order_s = np.argsort(smol, kind="stable")
    per_s = np.bincount(smol, minlength=n_mol)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mol)]

    inst_passes: list[tuple[str, str | None, list[Any]]] = [("", base_inst_ov, base_insts)]
    if run_unk_pass:
        inst_passes.append(("unkinst_", "unknown", apply_instrument_override(raw_insts, "unknown")))
    for ov in extra_inst_ovs:
        inst_passes.append((f"inst_{INSTRUMENT_OVERRIDE_SLUGS[ov]}_", ov, apply_instrument_override(raw_insts, ov)))
    pass_conds = {
        infix: _build_spectrum_conditions(adducts, p_insts, energies)
        for infix, _, p_insts in inst_passes
    }

    log(
        f"[infer_v3/flare] {len(tags)} ckpt(s), {n_active:,}/{n_rows:,} active rows, {n_c:,} unique SMILES, "
        f"{n_spec:,} spectra on {device} (strip_stereo={eff_strip_stereo}, inst_override={base_inst_ov}, "
        f"also_unknown_inst={run_unk_pass}, also_inst_overrides={extra_inst_ovs})"
    )

    models: dict[str, FlareMaxSimModel] = {}
    recs: dict[str, dict[str, Any]] = {}
    ck_shas: dict[str, str] = {}
    ckpt_ss: dict[str, bool] = {}
    eff_ss_by_tag: dict[str, bool] = {}
    spec_encoded: dict[str, dict[str, dict[str, Any]]] = {}
    used_masks: dict[str, dict[str, list[np.ndarray]]] = {}
    scores_out: dict[str, dict[str, np.ndarray]] = {}
    simulable_by_tag: dict[str, np.ndarray] = {}
    timing: dict[str, dict[str, float]] = {}

    out_keys_extra = (("p2a", "p2a"), ("a2p", "a2p"), ("global", "global"))
    simulable_act = np.zeros(n_active, dtype=bool)
    feat_total_s = 0.0

    def _encode_spectra_for_pass(m_obj: FlareMaxSimModel, itf_s: str, d_int_v: int, pass_insts: list[Any]) -> tuple[dict[str, Any], list[np.ndarray]]:
        if n_spec > 0:
            parts: list[dict[str, torch.Tensor]] = []
            with torch.autocast(device_type=device.type, enabled=False):
                for i in range(0, n_spec, spec_batch_size):
                    sl = slice(i, i + spec_batch_size)
                    qb = query_batch(
                        mzs[sl], its[sl], precs[sl], adducts[sl], pass_insts[sl], energies[sl],
                        intensity_transform=itf_s,
                    )
                    so = m_obj.encode_spectra(_move_spec_batch(qb, device))
                    parts.append({k: v.detach().cpu() for k, v in so.items()})
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
            pt = torch.zeros((n_spec, max_p, d_int_v), dtype=torch.float32)
            pm = torch.zeros((n_spec, max_p), dtype=torch.bool)
            pw = torch.zeros((n_spec, max_p), dtype=torch.float32)
            pg = torch.zeros((n_spec, d_int_v), dtype=torch.float32)
            cur = 0
            for p in parts:
                b, np_c, _ = p["peak_tokens"].shape
                pt[cur : cur + b, :np_c] = p["peak_tokens"]
                pm[cur : cur + b, :np_c] = p["peak_mask"]
                pw[cur : cur + b, :np_c] = p["peak_weights"]
                pg[cur : cur + b] = p["global_vec"]
                cur += b
            finite = (
                torch.isfinite(pg).all(dim=1)
                & torch.isfinite(pt).all(dim=(1, 2))
                & torch.isfinite(pw).all(dim=1)
            ).numpy()
        else:
            pt = torch.zeros((0, 1, d_int_v), dtype=torch.float32)
            pm = torch.zeros((0, 1), dtype=torch.bool)
            pw = torch.zeros((0, 1), dtype=torch.float32)
            pg = torch.zeros((0, d_int_v), dtype=torch.float32)
            finite = np.zeros(0, dtype=bool)
        se_d = {
            "p": pt, "pm": pm, "pw": pw, "pg": pg,
            "alpha": float(m_obj.scorer.alpha.item()),
            "gamma": float(m_obj.scorer.gamma.item()),
            "d_int": d_int_v,
            "spec_nonfinite": int((~finite).sum()),
        }
        um_l = [contrastive.used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of]
        return se_d, um_l

    try:
        for tag, ckpt_p in flare_ckpts.items():
            t_l = time.monotonic()
            ck_shas[tag] = file_sha256(ckpt_p)
            m, rec = FlareMaxSimModel.load(ckpt_p, device=device)
            m.configure_fast_path(
                sparse_front_end=True,
                ff_fourier_bf16=False,
                use_sdpa=True,
                compile_dreams=False,
                compile_graphormer=False,
            )
            models[tag] = m
            recs[tag] = rec
            ckpt_ss[tag] = bool(m.strip_stereo)
            eff_ss_by_tag[tag] = bool(m.strip_stereo) or eff_strip_stereo
            simulable_by_tag[tag] = np.zeros(n_active, dtype=bool)
            dt_load = time.monotonic() - t_l

            col_dict: dict[str, np.ndarray] = {}
            for infix, _, _ in inst_passes:
                for _, suf in PRESET_SUFFIXES:
                    col_dict[f"flare_{tag}_{infix}score_{suf}"] = np.full(n_active, np.nan, dtype=np.float64)
                    col_dict[f"flare_{tag}_{infix}maxsim_{suf}"] = np.full(n_active, np.nan, dtype=np.float64)
            for suf_k, _ in out_keys_extra:
                col_dict[f"flare_{tag}_{suf_k}_fe"] = np.full(n_active, np.nan, dtype=np.float64)
            scores_out[tag] = col_dict

            itf = str(rec.get("intensity_transform", "linear"))
            d_int = int(m.spec_encoder.d_int)
            t_sp = time.monotonic()
            spec_encoded[tag] = {}
            used_masks[tag] = {}
            for infix, _, p_insts in inst_passes:
                se_p, um_p = _encode_spectra_for_pass(m, itf, d_int, p_insts)
                spec_encoded[tag][infix] = se_p
                used_masks[tag][infix] = um_p
            dt_spec = time.monotonic() - t_sp
            timing[tag] = {
                "load_s": round(dt_load, 2),
                "embed_spectra_s": round(dt_spec, 2),
                "embed_mols_s": 0.0,
                "score_s": 0.0,
            }
            log(
                f"  [flare/{tag}] loaded (cond_mol={m.is_molecule_conditioned}, d_int={d_int}, "
                f"proj={m.spec_encoder.proj_kind}, attn={m.attention_mask_mode}, "
                f"strip_stereo={eff_ss_by_tag[tag]}[ckpt={ckpt_ss[tag]}], "
                f"sim_inst={bool(m.use_simulated_inst_token)}) & embedded {n_spec:,} spectra "
                f"x {len(inst_passes)} pass(es) in {dt_spec:.2f}s"
            )

        if n_active > 0 and n_spec > 0:
            by_cid = np.argsort(row_cid, kind="stable")
            cid_bounds = np.searchsorted(row_cid[by_cid], np.arange(n_c + 1))
            uniq_ss_vals = sorted(set(eff_ss_by_tag.values()))

            for c0 in range(0, n_c, chunk_smis):
                c1 = min(c0 + chunk_smis, n_c)
                rows_chunk = by_cid[cid_bounds[c0] : cid_bounds[c1]]
                rows_chunk = rows_chunk[np.argsort(s_mol[rows_chunk], kind="stable")]
                local_cids = row_cid[rows_chunk] - c0

                chunk_by_ss: dict[bool, tuple[list[dict[str, Any] | None], list[int], np.ndarray, np.ndarray, np.ndarray]] = {}
                for ss_val in uniq_ss_vals:
                    t_f = time.monotonic()
                    g_ss = featurize_unique_smiles(uniq_smis[c0:c1], processes=workers, strip_stereo=ss_val)
                    feat_total_s += time.monotonic() - t_f
                    valid_local = [i for i, g in enumerate(g_ss) if g is not None]
                    valid_set = set(valid_local)
                    valid_sorted_ss = sorted(valid_local, key=lambda i: int(g_ss[i]["num_atoms"]))
                    is_ok_row = np.fromiter((int(lc) in valid_set for lc in local_cids), dtype=bool, count=len(local_cids))
                    ok_rows_ss = rows_chunk[is_ok_row]
                    seg_ss = np.flatnonzero(np.r_[True, s_mol[ok_rows_ss][1:] != s_mol[ok_rows_ss][:-1]]) if len(ok_rows_ss) else np.zeros(0, dtype=np.int64)
                    chunk_by_ss[ss_val] = (g_ss, valid_sorted_ss, is_ok_row, ok_rows_ss, seg_ss)

                for tag in tags:
                    m = models[tag]
                    out_d = scores_out[tag]
                    graphs, valid_sorted, is_ok_row, ok_rows, seg = chunk_by_ss[eff_ss_by_tag[tag]]
                    simulable_by_tag[tag][rows_chunk] = is_ok_row
                    if len(ok_rows) == 0:
                        continue

                    if m.is_molecule_conditioned:
                        for infix, _, _ in inst_passes:
                            se = spec_encoded[tag][infix]
                            um_tag = used_masks[tag][infix]
                            d_int = se["d_int"]
                            alpha, gamma = se["alpha"], se["gamma"]
                            sp_cids_all, u_ad_p, u_in_p, u_en_p = pass_conds[infix]

                            t_m = time.monotonic()
                            pairs_needed = _collect_needed_mol_cond_pairs(
                                ok_rows, seg, s_mol, row_cid, c0, spec_of, um_tag, sp_cids_all
                            )
                            pairs_sorted = sorted(pairs_needed, key=lambda pair: int(graphs[pair[0]]["num_atoms"]))
                            enc_cond_map = _encode_conditioned_molecules_on_model(
                                m, device, graphs, pairs_sorted, u_ad_p, u_in_p, u_en_p, mol_batch_size
                            )
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            timing[tag]["embed_mols_s"] += time.monotonic() - t_m

                            t_sc = time.monotonic()
                            score_keys = ("score", "maxsim", "p2a", "a2p", "global") if infix == "" else ("score", "maxsim")
                            with torch.autocast(device_type=device.type, enabled=False):
                                for lo, hi in zip(seg, np.r_[seg[1:], len(ok_rows)]):
                                    rr = ok_rows[lo:hi]
                                    mi = int(s_mol[rr[0]])
                                    sp_idx = spec_of[mi]
                                    if not len(sp_idx):
                                        continue
                                    use = um_tag[mi]
                                    if not use.any():
                                        continue
                                    sp_u = sp_idx[use]
                                    n_u = len(sp_u)
                                    lcs = (row_cid[rr] - c0).tolist()
                                    k_r = len(lcs)
                                    max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                                    sp_cids = sp_cids_all[sp_u]

                                    mats = {rk: np.empty((n_u, k_r), dtype=np.float32) for rk in score_keys}
                                    for cid_cond in np.unique(sp_cids).tolist():
                                        pos_in_u = np.flatnonzero(sp_cids == cid_cond)
                                        sp_g = sp_u[pos_in_u]
                                        a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                                        a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                                        a_g = torch.zeros((k_r, d_int), dtype=torch.float32)
                                        for j, lc in enumerate(lcs):
                                            t_a, g_a = enc_cond_map[(int(lc), int(cid_cond))]
                                            na = int(t_a.shape[0])
                                            a_t[j, :na] = t_a.float()
                                            a_m[j, :na] = True
                                            a_g[j] = g_a
                                        pm_g = se["pm"][sp_g]
                                        col_any = pm_g.any(dim=0)
                                        last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                                        res = score_candidates(
                                            se["p"][sp_g, :last_p].to(device),
                                            pm_g[:, :last_p].to(device),
                                            se["pw"][sp_g, :last_p].to(device),
                                            se["pg"][sp_g].to(device),
                                            a_t.to(device),
                                            a_m.to(device),
                                            a_g.to(device),
                                            alpha=alpha,
                                            gamma=gamma,
                                        )
                                        for rk in score_keys:
                                            mats[rk][pos_in_u] = res[rk].detach().cpu().numpy().astype(np.float32)

                                    for pname, suf in PRESET_SUFFIXES:
                                        w_p = w_by_preset[pname][sp_u]
                                        for res_k in ("score", "maxsim"):
                                            pooled = contrastive.weighted_mean(mats[res_k], w_p, capped=False)
                                            out_d[f"flare_{tag}_{infix}{res_k}_{suf}"][rr] = np.where(np.isfinite(pooled), pooled, np.nan)
                                    if infix == "":
                                        w_fe = w_by_preset["formate_equal"][sp_u]
                                        for suf_k, res_k in out_keys_extra:
                                            pooled = contrastive.weighted_mean(mats[res_k], w_fe, capped=False)
                                            out_d[f"flare_{tag}_{suf_k}_fe"][rr] = np.where(np.isfinite(pooled), pooled, np.nan)
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            timing[tag]["score_s"] += time.monotonic() - t_sc
                            del enc_cond_map, pairs_needed, pairs_sorted
                            _free_mem()
                    else:
                        d_int = spec_encoded[tag][""]["d_int"]
                        t_m = time.monotonic()
                        atom_toks: list[torch.Tensor | None] = [None] * (c1 - c0)
                        mol_globs = torch.zeros((c1 - c0, d_int), dtype=torch.float32)
                        with torch.autocast(device_type=device.type, enabled=False):
                            for bi in range(0, len(valid_sorted), mol_batch_size):
                                b_loc = valid_sorted[bi : bi + mol_batch_size]
                                gb_cpu = collate_compact_graphs([graphs[i] for i in b_loc])
                                validate_compact_graph_batch(gb_cpu)
                                mo = m.encode_molecules(move_graph_batch(gb_cpu, device))
                                at_cpu = mo["atom_tokens"].detach().cpu().to(torch.float16)
                                gv_cpu = mo["global_vec"].detach().cpu().float()
                                for j, loc_i in enumerate(b_loc):
                                    na = int(graphs[loc_i]["num_atoms"])
                                    atom_toks[loc_i] = at_cpu[j, :na]
                                    mol_globs[loc_i] = gv_cpu[j]
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        timing[tag]["embed_mols_s"] += time.monotonic() - t_m

                        for infix, _, _ in inst_passes:
                            se = spec_encoded[tag][infix]
                            um_tag = used_masks[tag][infix]
                            alpha, gamma = se["alpha"], se["gamma"]
                            t_sc = time.monotonic()
                            with torch.autocast(device_type=device.type, enabled=False):
                                for lo, hi in zip(seg, np.r_[seg[1:], len(ok_rows)]):
                                    rr = ok_rows[lo:hi]
                                    mi = int(s_mol[rr[0]])
                                    sp_idx = spec_of[mi]
                                    if not len(sp_idx):
                                        continue
                                    use = um_tag[mi]
                                    if not use.any():
                                        continue
                                    sp_u = sp_idx[use]
                                    lcs = (row_cid[rr] - c0).tolist()
                                    max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                                    k_r = len(lcs)
                                    a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                                    a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                                    for j, lc in enumerate(lcs):
                                        t_a = atom_toks[lc]
                                        assert t_a is not None
                                        na = int(t_a.shape[0])
                                        a_t[j, :na] = t_a.float()
                                        a_m[j, :na] = True
                                    a_g = mol_globs[lcs]

                                    pm_u = se["pm"][sp_u]
                                    col_any = pm_u.any(dim=0)
                                    last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                                    res = score_candidates(
                                        se["p"][sp_u, :last_p].to(device),
                                        pm_u[:, :last_p].to(device),
                                        se["pw"][sp_u, :last_p].to(device),
                                        se["pg"][sp_u].to(device),
                                        a_t.to(device),
                                        a_m.to(device),
                                        a_g.to(device),
                                        alpha=alpha,
                                        gamma=gamma,
                                    )
                                    for res_k in ("score", "maxsim"):
                                        mat = res[res_k].detach().cpu().numpy().astype(np.float32)
                                        for pname, suf in PRESET_SUFFIXES:
                                            pooled = contrastive.weighted_mean(mat, w_by_preset[pname][sp_u], capped=False)
                                            out_d[f"flare_{tag}_{infix}{res_k}_{suf}"][rr] = np.where(np.isfinite(pooled), pooled, np.nan)
                                    if infix == "":
                                        w_fe = w_by_preset["formate_equal"][sp_u]
                                        for suf_k, res_k in out_keys_extra:
                                            mat = res[res_k].detach().cpu().numpy().astype(np.float32)
                                            pooled = contrastive.weighted_mean(mat, w_fe, capped=False)
                                            out_d[f"flare_{tag}_{suf_k}_fe"][rr] = np.where(np.isfinite(pooled), pooled, np.nan)
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            timing[tag]["score_s"] += time.monotonic() - t_sc
                        del atom_toks, mol_globs
                        _free_mem()
                del chunk_by_ss, rows_chunk
                _free_mem()
                log(f"  [flare] chunk {c1:,}/{n_c:,} SMILES done (elapsed {time.monotonic() - t0:.1f}s)")

        # Scatter active rows back to full input row order
        if tags:
            simulable_act = np.logical_or.reduce([simulable_by_tag[t] for t in tags])
        simulable_full = np.zeros(n_rows, dtype=bool)
        simulable_full[active_idx] = simulable_act
        cols: dict[str, Any] = {
            "dataset": cand_df["dataset"].astype(str).to_numpy(),
            "molecule_id": cand_df["molecule_id"].astype(str).to_numpy(),
            "key": cand_df["key"].astype(str).to_numpy(),
            "orig_row": cand_df["orig_row"].to_numpy(np.int64),
            "simulable": simulable_full,
        }
        meta_out: dict[str, Any] = {}
        col_meta_out: dict[str, dict[str, Any]] = {}
        for tag in tags:
            m = models.pop(tag)
            timing[tag]["embed_mols_s"] = round(timing[tag]["embed_mols_s"], 2)
            timing[tag]["score_s"] = round(timing[tag]["score_s"], 2)
            for col_name, arr_act in scores_out.pop(tag).items():
                full_arr = np.full(n_rows, np.nan, dtype=np.float64)
                full_arr[active_idx] = arr_act
                cols[col_name] = full_arr
            for infix, pass_ov, _ in inst_passes:
                for _, suf in PRESET_SUFFIXES:
                    for metric_k in ("score", "maxsim"):
                        col_meta_out[f"flare_{tag}_{infix}{metric_k}_{suf}"] = {
                            "tag": tag,
                            "strip_stereo": eff_ss_by_tag[tag],
                            "instrument_override": pass_ov,
                        }
            for suf_k, _ in out_keys_extra:
                col_meta_out[f"flare_{tag}_{suf_k}_fe"] = {
                    "tag": tag,
                    "strip_stereo": eff_ss_by_tag[tag],
                    "instrument_override": base_inst_ov,
                }
            st_fe = _array_health_stats(cols[f"flare_{tag}_score_fe"], row_mol, n_mol, active_mask=active_mask)
            st_ma = _array_health_stats(cols[f"flare_{tag}_score_ma"], row_mol, n_mol, active_mask=active_mask)
            se_tag = spec_encoded.pop(tag)
            entry_meta: dict[str, Any] = {
                "path": str(flare_ckpts[tag].resolve()),
                "sha256": ck_shas[tag],
                "d_int": int(m.spec_encoder.d_int),
                "condition_molecule": bool(m.is_molecule_conditioned),
                "proj_kind": str(m.spec_encoder.proj_kind),
                "attention_mask_mode": str(m.attention_mask_mode),
                "intensity_transform": str(recs[tag].get("intensity_transform", "linear")),
                "ckpt_strip_stereo": ckpt_ss[tag],
                "strip_stereo": eff_ss_by_tag[tag],
                "use_simulated_inst_token": bool(m.use_simulated_inst_token),
                "instrument_vocab_size": int(m.instrument_vocab_size),
                "instrument_override": base_inst_ov,
                "also_unknown_inst": run_unk_pass,
                "also_inst_overrides": list(extra_inst_ovs),
                "scalars": m.scorer.scalar_values(),
                "within_mol_std_fe": st_fe["within_mol_std"],
                "within_mol_std_ma": st_ma["within_mol_std"],
                "stats_score_fe": st_fe,
                "stats_score_ma": st_ma,
                "spec_nonfinite": se_tag[""]["spec_nonfinite"],
                "timing_s": timing[tag],
            }
            if run_unk_pass:
                st_unk_fe = _array_health_stats(cols[f"flare_{tag}_unkinst_score_fe"], row_mol, n_mol, active_mask=active_mask)
                st_unk_ma = _array_health_stats(cols[f"flare_{tag}_unkinst_score_ma"], row_mol, n_mol, active_mask=active_mask)
                entry_meta["stats_unkinst_score_fe"] = st_unk_fe
                entry_meta["stats_unkinst_score_ma"] = st_unk_ma
                entry_meta["spec_nonfinite_unkinst"] = se_tag["unkinst_"]["spec_nonfinite"]
            if extra_inst_ovs:
                extra_st: dict[str, dict[str, Any]] = {}
                for ov in extra_inst_ovs:
                    slug = INSTRUMENT_OVERRIDE_SLUGS[ov]
                    inf_s = f"inst_{slug}_"
                    extra_st[ov] = {
                        "slug": slug,
                        "stats_score_fe": _array_health_stats(cols[f"flare_{tag}_{inf_s}score_fe"], row_mol, n_mol, active_mask=active_mask),
                        "stats_score_ma": _array_health_stats(cols[f"flare_{tag}_{inf_s}score_ma"], row_mol, n_mol, active_mask=active_mask),
                        "spec_nonfinite": se_tag[inf_s]["spec_nonfinite"],
                    }
                entry_meta["extra_override_stats"] = extra_st
            meta_out[tag] = entry_meta
            del m
            _free_mem()
    finally:
        models.clear()
        spec_encoded.clear()
        scores_out.clear()
        _free_mem()

    out_path = out_dir / "flare_v3_scores.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(cols), preserve_index=False), out_path, compression="zstd")
    summary = {
        "parquet": str(out_path),
        "parquet_sha256": file_sha256(out_path),
        "rows": int(n_rows),
        "active_rows": int(n_active),
        "unique_smiles": int(n_c),
        "unsimulable_active_rows": int((~simulable_act).sum()),
        "strip_stereo": eff_strip_stereo,
        "effective_strip_stereo_by_tag": {t: eff_ss_by_tag[t] for t in tags},
        "instrument_override": base_inst_ov,
        "also_unknown_inst": run_unk_pass,
        "also_inst_overrides": list(extra_inst_ovs),
        "override_slugs": {ov: INSTRUMENT_OVERRIDE_SLUGS[ov] for ov in extra_inst_ovs},
        "featurize_smiles_s": round(feat_total_s, 2),
        "total_s": round(time.monotonic() - t0, 2),
        "checkpoints": meta_out,
        "column_metadata": col_meta_out,
    }
    log(f"[infer_v3/flare] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {summary['total_s']}s")
    return out_path, summary


# ---------------------------------------------------------------------------------------------------
# 3. GLACIER v3 Inference (exact query_spectra_routed + simulate_missing_multi + routed_cosines)
# ---------------------------------------------------------------------------------------------------

def _dataset_query_spectra_routed(
    spec_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    row_mol: np.ndarray,
    *,
    polarity_filter: str,
    pos_mode: str = "mh",
    pos_adducts: tuple[str, ...] | None = None,
    pos_preserve_adduct_ions: bool = False,
    neg_mode: str | None = None,
    neg_null_policy: str | None = None,
    neg_preserve_adduct_ions: bool = False,
    gnps_35ev: bool = False,
) -> dict[int, list]:
    """Call production `simulated.query_spectra_routed` cleanly per dataset and remap to global `row_mol` codes."""
    q_global: dict[int, list] = {}
    with tempfile.TemporaryDirectory(prefix="v3_glacier_spec_") as td:
        td_p = Path(td)
        for ds in sorted(cand_df["dataset"].astype(str).unique().tolist()):
            ds_c = cand_df[cand_df["dataset"].astype(str) == ds]
            ds_s = spec_df[spec_df["dataset"].astype(str) == ds]
            if len(ds_c) == 0 or len(ds_s) == 0:
                continue
            # Map local ds molecule_id -> global row_mol code
            ds_row_idx = ds_c.index.to_numpy(np.int64)
            mid_to_global: dict[str, int] = {}
            for mid, gcode in zip(ds_c["molecule_id"].astype(str).tolist(), row_mol[ds_row_idx].tolist()):
                if mid not in mid_to_global:
                    mid_to_global[mid] = int(gcode)
            ds_mols = sorted(mid_to_global.keys())
            ds_spec_p = td_p / f"{ds}_spectra.parquet"
            pq.write_table(pa.Table.from_pandas(ds_s, preserve_index=False), ds_spec_p)

            null_pol = "35ev" if (gnps_35ev and ds == "gnps_timstof_stress") else "merge204060"
            em = False if (gnps_35ev and ds == "gnps_timstof_stress") else True
            eff_neg_null = ("35ev" if (gnps_35ev and ds == "gnps_timstof_stress") else neg_null_policy) if neg_mode else None

            q_ds, _ = simulated.query_spectra_routed(
                ds_spec_p,
                ds_mols,
                null_policy=null_pol,
                merge_mode="bpi",
                energy_match=em,
                neg_mode=neg_mode,
                neg_instrument="timsTOF",
                pos_mode=pos_mode,
                neg_null_policy=eff_neg_null,
                pos_adducts=pos_adducts,
                neg_preserve_adduct_ions=neg_preserve_adduct_ions,
                pos_preserve_adduct_ions=pos_preserve_adduct_ions,
                ion_loss_mode="legacy",
            )
            for local_mi, entries in q_ds.items():
                kept = [e for e in entries if e[4] == polarity_filter]
                if kept:
                    q_global[mid_to_global[ds_mols[local_mi]]] = kept
    return q_global


def infer_glaciers(
    cand_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    row_mol: np.ndarray,
    n_mol: int,
    glacier_pos_ckpts: dict[str, Path],
    glacier_neg_ckpts: dict[str, Path],
    out_dir: Path,
    *,
    active_mask: np.ndarray | None = None,
    device_str: str = "auto",
    batch_size: int = 64,
    score_workers: int = 4,
    threads: int = 4,
    score_pos_mh: bool = True,
    gnps_35ev: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Simulate each `(smiles, adduct, energy)` ONCE per GLACIER checkpoint and score exact `routed_cosines`.

    Stores per-row float64 similarities AND exact comparable-spectrum counts (`*_n` int16) so ANY
    `(pos_ckpt, neg_ckpt)` pair reproduces exact `simulated.candidate_routed_similarity` to `< 1e-12`!
    """
    t0 = time.monotonic()
    eff_score_workers = max(1, min(int(score_workers), 4))
    n_rows = len(cand_df)
    active_idx = np.arange(n_rows, dtype=np.int64) if active_mask is None else np.flatnonzero(active_mask)
    smis_all = cand_df["smiles"].fillna("").astype(str).to_numpy(dtype=object)
    act_mol = row_mol[active_idx]
    act_smis = smis_all[active_idx]

    # Per-molecule raw polarity & adduct metadata (helpful for downstream diagnostics)
    spec_dm = (spec_df["dataset"].astype(str) + "::" + spec_df["molecule_id"].astype(str)).tolist()
    cand_dm = (cand_df["dataset"].astype(str) + "::" + cand_df["molecule_id"].astype(str)).tolist()
    dm_to_code = {dm: int(c) for dm, c in zip(cand_dm, row_mol.tolist())}
    n_pos_raw = np.zeros(n_mol, dtype=np.int16)
    n_neg_raw = np.zeros(n_mol, dtype=np.int16)
    has_na_k = np.zeros(n_mol, dtype=bool)
    has_non_mh = np.zeros(n_mol, dtype=bool)
    for dm, raw_ad in zip(spec_dm, spec_df["adduct"].tolist()):
        mc = dm_to_code.get(dm)
        if mc is None:
            continue
        na = norm_adduct(raw_ad)
        if na.endswith("+"):
            n_pos_raw[mc] += 1
        elif na.endswith("-"):
            n_neg_raw[mc] += 1
        if na in NA_K_ADDUCTS:
            has_na_k[mc] = True
        if na and na != "[M+H]+":
            has_non_mh[mc] = True

    pol_by_mol = np.where(
        (n_pos_raw > 0) & (n_neg_raw > 0),
        "both",
        np.where(n_pos_raw > 0, "pos_only", np.where(n_neg_raw > 0, "neg_only", "none")),
    )

    cols: dict[str, Any] = {
        "dataset": cand_df["dataset"].astype(str).to_numpy(),
        "molecule_id": cand_df["molecule_id"].astype(str).to_numpy(),
        "key": cand_df["key"].astype(str).to_numpy(),
        "orig_row": cand_df["orig_row"].to_numpy(np.int64),
        "n_pos_spec_raw": n_pos_raw[row_mol],
        "n_neg_spec_raw": n_neg_raw[row_mol],
        "has_na_k_spec": has_na_k[row_mol],
        "has_non_mh_spec": has_non_mh[row_mol],
        "polarity": pol_by_mol[row_mol],
    }

    pos_meta: dict[str, Any] = {}
    neg_meta: dict[str, Any] = {}

    # --- Positive GLACIER checkpoints ---
    for tag, ckpt_p in glacier_pos_ckpts.items():
        tp0 = time.monotonic()
        ck_sha = file_sha256(ckpt_p)
        caps = timstof.checkpoint_capabilities(ckpt_p)
        if caps["supported_adducts"]:
            eff_pos_adducts: tuple[str, ...] | None = tuple(caps["supported_adducts"])
        elif caps["pos_adduct_channels"]:
            eff_pos_adducts = timstof.POS_V3_SUPPORTED_ADDUCTS
        else:
            eff_pos_adducts = None
        eff_pos_preserve = bool(caps["pos_adduct_channels"])

        q_pos_ae = _dataset_query_spectra_routed(
            spec_df, cand_df, row_mol,
            polarity_filter="H",
            pos_mode="adduct_energy",
            pos_adducts=eff_pos_adducts,
            pos_preserve_adduct_ions=eff_pos_preserve,
            gnps_35ev=gnps_35ev,
        )
        q_pos_mh = (
            _dataset_query_spectra_routed(
                spec_df, cand_df, row_mol,
                polarity_filter="H",
                pos_mode="mh",
                pos_adducts=None,
                pos_preserve_adduct_ions=False,
                gnps_35ev=gnps_35ev,
            )
            if score_pos_mh
            else {}
        )

        # Union all (adduct, energy, "timsTOF") jobs across ae and mh so every (smiles, adduct, energy) simulates ONCE!
        need_by_setting: dict[tuple[str, float, str], set[str]] = {}
        for m_c, s_v in zip(act_mol.tolist(), act_smis.tolist()):
            s_str = str(s_v)
            for ent in q_pos_ae.get(m_c, ()):
                pos_ad = ent[6] if len(ent) >= 7 and ent[6] is not None else "[M+H]+"
                for ev, _ in ent[5]:
                    need_by_setting.setdefault((pos_ad, float(ev), "timsTOF"), set()).add(s_str)
            for ent in q_pos_mh.get(m_c, ()):
                for ev, _ in ent[5]:
                    need_by_setting.setdefault(("[M+H]+", float(ev), "timsTOF"), set()).add(s_str)

        jobs = {k: sorted(v) for k, v in need_by_setting.items() if v}
        log(
            f"[infer_v3/glacier_pos/{tag}] caps={caps} | simulating {sum(len(v) for v in jobs.values()):,} jobs "
            f"across {len(jobs)} setting(s) on {device_str}..."
        )
        t_sim = time.monotonic()
        sims_by_setting, sim_counts = simulated.simulate_missing_multi(
            jobs,
            ckpt_p,
            expected_sha256=ck_sha,
            processes=max(1, eff_score_workers // max(1, int(threads))),
            threads=int(threads),
            log=log,
            device=device_str,
            batch_size=int(batch_size),
        )
        dt_sim = time.monotonic() - t_sim

        pos_sims_by_key = {(k[0], float(k[1])): d for k, d in sims_by_setting.items()}
        pos_sims_by_e = {float(k[1]): d for k, d in sims_by_setting.items() if k[0] == "[M+H]+"}

        # Score ae
        t_sc = time.monotonic()
        g_ae = np.full(n_rows, np.nan, dtype=np.float64)
        n_ae_mol = np.array([len(q_pos_ae.get(mi, ())) for mi in range(n_mol)], dtype=np.int16)
        has_ae = np.array([m_c in q_pos_ae for m_c in act_mol.tolist()], dtype=bool)
        if has_ae.any():
            sel = active_idx[has_ae]
            g_ae[sel] = simulated.routed_cosines(
                row_mol[sel], smis_all[sel], q_pos_ae, {}, {},
                pos_sims_by_key=pos_sims_by_key,
                metric="hybrid", entropy_weight=0.5, processes=eff_score_workers,
            )
        cols[f"g3p_{tag}_ae"] = g_ae
        cols[f"g3p_{tag}_ae_n"] = np.where(np.isfinite(g_ae), n_ae_mol[row_mol], 0).astype(np.int16)

        # Score mh
        g_mh = np.full(n_rows, np.nan, dtype=np.float64)
        n_mh_mol = np.array([len(q_pos_mh.get(mi, ())) for mi in range(n_mol)], dtype=np.int16)
        if score_pos_mh:
            has_mh = np.array([m_c in q_pos_mh for m_c in act_mol.tolist()], dtype=bool)
            if has_mh.any():
                sel = active_idx[has_mh]
                g_mh[sel] = simulated.routed_cosines(
                    row_mol[sel], smis_all[sel], q_pos_mh, pos_sims_by_e, {},
                    metric="hybrid", entropy_weight=0.5, processes=eff_score_workers,
                )
            cols[f"g3p_{tag}_mh"] = g_mh
            cols[f"g3p_{tag}_mh_n"] = np.where(np.isfinite(g_mh), n_mh_mol[row_mol], 0).astype(np.int16)
        dt_sc = time.monotonic() - t_sc

        st_ae = _array_health_stats(g_ae, row_mol, n_mol, active_mask=active_mask)
        st_mh = _array_health_stats(g_mh, row_mol, n_mol, active_mask=active_mask) if score_pos_mh else None
        pos_meta[tag] = {
            "path": str(ckpt_p.resolve()),
            "sha256": ck_sha,
            "capabilities": {k: (list(v) if isinstance(v, tuple) else v) for k, v in caps.items()},
            "eff_pos_adducts": list(eff_pos_adducts) if eff_pos_adducts else None,
            "eff_pos_preserve_adduct_ions": eff_pos_preserve,
            "sim_counts": sim_counts,
            "stats_ae": st_ae,
            "stats_mh": st_mh,
            "timing_s": {"simulate_s": round(dt_sim, 2), "score_s": round(dt_sc, 2), "total_s": round(time.monotonic() - tp0, 2)},
        }
        del sims_by_setting, pos_sims_by_key, pos_sims_by_e, q_pos_ae, q_pos_mh, jobs, need_by_setting
        _free_mem()

    # --- Negative GLACIER checkpoints ---
    for tag, ckpt_p in glacier_neg_ckpts.items():
        tn0 = time.monotonic()
        ck_sha = file_sha256(ckpt_p)
        caps = timstof.checkpoint_capabilities(ckpt_p)
        eff_neg_preserve = bool(caps["adduct_ion_channels"])

        q_neg_inh = _dataset_query_spectra_routed(
            spec_df, cand_df, row_mol,
            polarity_filter="N",
            pos_mode="mh",
            neg_mode="adduct_energy",
            neg_null_policy="inherit",
            neg_preserve_adduct_ions=eff_neg_preserve,
            gnps_35ev=gnps_35ev,
        )
        q_neg_35 = _dataset_query_spectra_routed(
            spec_df, cand_df, row_mol,
            polarity_filter="N",
            pos_mode="mh",
            neg_mode="adduct_energy",
            neg_null_policy="35ev",
            neg_preserve_adduct_ions=eff_neg_preserve,
            gnps_35ev=gnps_35ev,
        )

        # Union all (adduct, energy, instrument) jobs across inherit and 35ev so each simulates ONCE!
        need_by_setting = {}
        for m_c, s_v in zip(act_mol.tolist(), act_smis.tolist()):
            s_str = str(s_v)
            for q_src in (q_neg_inh, q_neg_35):
                for ent in q_src.get(m_c, ()):
                    neg_ad = ent[6] if len(ent) >= 7 and ent[6] is not None else "[M-H]-"
                    neg_inst = ent[7] if len(ent) >= 8 and ent[7] is not None else "timsTOF"
                    for ev, _ in ent[5]:
                        need_by_setting.setdefault((neg_ad, float(ev), neg_inst), set()).add(s_str)

        jobs = {k: sorted(v) for k, v in need_by_setting.items() if v}
        log(
            f"[infer_v3/glacier_neg/{tag}] caps={caps} | simulating {sum(len(v) for v in jobs.values()):,} jobs "
            f"across {len(jobs)} setting(s) on {device_str}..."
        )
        t_sim = time.monotonic()
        sims_by_setting, sim_counts = simulated.simulate_missing_multi(
            jobs,
            ckpt_p,
            expected_sha256=ck_sha,
            processes=max(1, eff_score_workers // max(1, int(threads))),
            threads=int(threads),
            log=log,
            device=device_str,
            batch_size=int(batch_size),
        )
        dt_sim = time.monotonic() - t_sim

        t_sc = time.monotonic()
        for suf, q_src in (("inh", q_neg_inh), ("35ev", q_neg_35)):
            g_arr = np.full(n_rows, np.nan, dtype=np.float64)
            n_mol_arr = np.array([len(q_src.get(mi, ())) for mi in range(n_mol)], dtype=np.int16)
            has_q = np.array([m_c in q_src for m_c in act_mol.tolist()], dtype=bool)
            if has_q.any():
                sel = active_idx[has_q]
                g_arr[sel] = simulated.routed_cosines(
                    row_mol[sel], smis_all[sel], q_src, {}, {},
                    neg_sims_by_key=sims_by_setting,
                    metric="hybrid", entropy_weight=0.5, processes=eff_score_workers,
                )
            cols[f"g3n_{tag}_{suf}"] = g_arr
            cols[f"g3n_{tag}_{suf}_n"] = np.where(np.isfinite(g_arr), n_mol_arr[row_mol], 0).astype(np.int16)
        dt_sc = time.monotonic() - t_sc

        st_inh = _array_health_stats(cols[f"g3n_{tag}_inh"], row_mol, n_mol, active_mask=active_mask)
        st_35 = _array_health_stats(cols[f"g3n_{tag}_35ev"], row_mol, n_mol, active_mask=active_mask)
        neg_meta[tag] = {
            "path": str(ckpt_p.resolve()),
            "sha256": ck_sha,
            "capabilities": {k: (list(v) if isinstance(v, tuple) else v) for k, v in caps.items()},
            "eff_neg_preserve_adduct_ions": eff_neg_preserve,
            "sim_counts": sim_counts,
            "stats_inh": st_inh,
            "stats_35ev": st_35,
            "timing_s": {"simulate_s": round(dt_sim, 2), "score_s": round(dt_sc, 2), "total_s": round(time.monotonic() - tn0, 2)},
        }
        del sims_by_setting, q_neg_inh, q_neg_35, jobs, need_by_setting
        _free_mem()

    out_path = out_dir / "glacier_v3_scores.parquet"
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(cols), preserve_index=False), out_path, compression="zstd")
    summary = {
        "parquet": str(out_path),
        "parquet_sha256": file_sha256(out_path),
        "rows": int(n_rows),
        "active_rows": int(len(active_idx)),
        "score_pos_mh": bool(score_pos_mh),
        "gnps_35ev": bool(gnps_35ev),
        "glacier_score_workers": int(eff_score_workers),
        "total_s": round(time.monotonic() - t0, 2),
        "pos_checkpoints": pos_meta,
        "neg_checkpoints": neg_meta,
    }
    log(f"[infer_v3/glacier] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {summary['total_s']}s")
    return out_path, summary


# ---------------------------------------------------------------------------------------------------
# Exact `in_shortlist` Loader (directory of `<dataset>.parquet` like SETRANK_DEV_CACHE OR single parquet)
# ---------------------------------------------------------------------------------------------------

def load_in_shortlist_mask(cand_df: pd.DataFrame, in_shortlist_src: str | Path) -> np.ndarray:
    """Attach boolean `in_shortlist` mask aligned 100% by `(dataset, molecule_id, key, orig_row)`."""
    src = Path(in_shortlist_src)
    req_ds = cand_df["dataset"].astype(str).to_numpy()
    req_mid = cand_df["molecule_id"].astype(str).to_numpy()
    req_key = cand_df["key"].astype(str).to_numpy()
    req_orig = cand_df["orig_row"].to_numpy(np.int64)
    uniq_ds = list(dict.fromkeys(req_ds.tolist()))

    if src.is_dir():
        frames = []
        for ds in uniq_ds:
            fp = src / f"{ds}.parquet"
            if not fp.is_file():
                raise FileNotFoundError(f"--in-shortlist-dir missing {fp}")
            d = pq.read_table(fp, columns=["molecule_id", "key", "orig_row", "in_shortlist"]).to_pandas()
            d.insert(0, "dataset", ds)
            frames.append(d)
        ref = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["dataset", "molecule_id", "key", "orig_row", "in_shortlist"]
        )
    elif src.is_file():
        ref = pq.read_table(src, columns=["dataset", "molecule_id", "key", "orig_row", "in_shortlist"]).to_pandas()
    else:
        raise FileNotFoundError(f"--in-shortlist-dir path does not exist: {src}")

    # Fast exact-row-order verification (matches full 396,292-row dev bundle)
    if (
        len(ref) == len(cand_df)
        and (ref["dataset"].astype(str).to_numpy() == req_ds).all()
        and (ref["molecule_id"].astype(str).to_numpy() == req_mid).all()
        and (ref["key"].astype(str).to_numpy() == req_key).all()
        and (ref["orig_row"].to_numpy(np.int64) == req_orig).all()
    ):
        return ref["in_shortlist"].to_numpy(dtype=bool)

    # General aligned lookup by (dataset, orig_row) with strict (molecule_id, key) check
    lookup: dict[tuple[str, int], tuple[str, str, bool]] = {}
    for ds_v, mid_v, k_v, or_v, sl_v in zip(
        ref["dataset"].astype(str).tolist(),
        ref["molecule_id"].astype(str).tolist(),
        ref["key"].astype(str).tolist(),
        ref["orig_row"].to_numpy(np.int64).tolist(),
        ref["in_shortlist"].to_numpy(dtype=bool).tolist(),
    ):
        lookup[(ds_v, int(or_v))] = (mid_v, k_v, bool(sl_v))

    out = np.zeros(len(cand_df), dtype=bool)
    for i, (ds_v, mid_v, k_v, or_v) in enumerate(zip(req_ds.tolist(), req_mid.tolist(), req_key.tolist(), req_orig.tolist())):
        hit = lookup.get((ds_v, int(or_v)))
        if hit is None:
            raise AssertionError(
                f"--in-shortlist-dir ({src}) missing row (dataset={ds_v!r}, orig_row={or_v}, key={k_v!r})"
            )
        if hit[0] != mid_v or hit[1] != k_v:
            raise AssertionError(
                f"--in-shortlist-dir ({src}) mismatch at (dataset={ds_v!r}, orig_row={or_v}): "
                f"got ({hit[0]!r}, {hit[1]!r}), want ({mid_v!r}, {k_v!r})"
            )
        out[i] = hit[2]
    return out


# ---------------------------------------------------------------------------------------------------
# Top-level Orchestrator
# ---------------------------------------------------------------------------------------------------

def run_v3_inference(
    candidates_parquet: Path,
    spectra_parquet: Path,
    out_dir: Path,
    *,
    ranker_ckpts: dict[str, Path] | None = None,
    flare_ckpts: dict[str, Path] | None = None,
    glacier_pos_ckpts: dict[str, Path] | None = None,
    glacier_neg_ckpts: dict[str, Path] | None = None,
    allow_external: bool = False,
    dev_locked_path: Path | None = None,
    verify_locked_local_paths: bool = True,
    device_str: str = "auto",
    shortlist_only: bool = False,
    in_shortlist_dir: Path | None = None,
    gnps_35ev: bool = False,
    score_pos_mh: bool = True,
    workers: int = 8,
    glacier_score_workers: int = 4,
    threads: int | None = None,
    flare_spec_batch_size: int = 256,
    flare_mol_batch_size: int = 256,
    flare_chunk_smis: int = 32768,
    flare_strip_stereo: bool = False,
    flare_instrument_override: str | None = None,
    flare_also_unknown_inst: bool = False,
    flare_also_inst_overrides: list[str] | tuple[str, ...] | str | None = None,
    ranker_instrument_override: str | None = None,
    ranker_also_inst_overrides: list[str] | tuple[str, ...] | str | None = None,
    glacier_batch_size: int = 64,
    ranker_keys_per_chunk: int = contrastive.KEYS_PER_CHUNK,
) -> dict[str, Any]:
    """Run strict-FP32 inference for any requested combination of Ranker v3, FLARE v3, and GLACIER v3."""
    t_all = time.monotonic()
    ranker_ckpts = dict(ranker_ckpts or {})
    flare_ckpts = dict(flare_ckpts or {})
    glacier_pos_ckpts = dict(glacier_pos_ckpts or {})
    glacier_neg_ckpts = dict(glacier_neg_ckpts or {})
    all_ckpts: list[Path] = [
        *ranker_ckpts.values(),
        *flare_ckpts.values(),
        *glacier_pos_ckpts.values(),
        *glacier_neg_ckpts.values(),
    ]
    if not all_ckpts:
        raise ValueError("Must provide at least one checkpoint (--ranker, --flare, --glacier-pos, or --glacier-neg)")
    for cp in all_ckpts:
        if not Path(cp).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {cp}")

    cand_p = Path(candidates_parquet)
    spec_p = Path(spectra_parquet)
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidates parquet not found: {cand_p}")
    if not spec_p.is_file():
        raise FileNotFoundError(f"Spectra parquet not found: {spec_p}")

    # Quick dataset check BEFORE loading full arrays
    cand_ds = set(pq.read_table(cand_p, columns=["dataset"]).column("dataset").to_pylist())
    spec_ds = set(pq.read_table(spec_p, columns=["dataset"]).column("dataset").to_pylist())
    assert_inference_casmi_lock(
        cand_ds | spec_ds,
        allow_external=allow_external,
        dev_locked_path=dev_locked_path,
        verify_files_on_disk=verify_locked_local_paths,
        requested_checkpoints=all_ckpts if allow_external else None,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_dev_str = contrastive.resolve_device(device_str)
    device = torch.device(resolved_dev_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif threads is not None:
        torch.set_num_threads(int(threads))

    cand_df = pq.read_table(cand_p).to_pandas()
    spec_df = pq.read_table(spec_p).to_pandas()
    req_cand_cols = ("dataset", "molecule_id", "key", "orig_row", "smiles")
    missing_c = [c for c in req_cand_cols if c not in cand_df.columns]
    if missing_c:
        raise ValueError(f"{cand_p} missing required columns {missing_c}")

    dm_cand = (cand_df["dataset"].astype(str) + "::" + cand_df["molecule_id"].astype(str)).tolist()
    uniq_dm = sorted(set(dm_cand))
    dm_to_id = {k: i for i, k in enumerate(uniq_dm)}
    n_mol = len(uniq_dm)
    row_mol = np.fromiter((dm_to_id[k] for k in dm_cand), dtype=np.int64, count=len(dm_cand))

    active_mask: np.ndarray | None = None
    eff_shortlist_only = bool(shortlist_only or in_shortlist_dir is not None)
    if in_shortlist_dir is not None:
        active_mask = load_in_shortlist_mask(cand_df, in_shortlist_dir)
    elif eff_shortlist_only:
        if "in_shortlist" not in cand_df.columns:
            raise ValueError(
                "--shortlist-only / --shortlist-only-rerankers requires 'in_shortlist' column in candidates parquet "
                "or --in-shortlist-dir <SETRANK_DEV_CACHE|mask.parquet>"
            )
        active_mask = cand_df["in_shortlist"].to_numpy(dtype=bool)

    adduct_cov = Counter(norm_adduct(a) for a in spec_df["adduct"].tolist())
    log(
        f"[infer_v3] datasets={sorted(cand_ds)} | rows={len(cand_df):,} | "
        f"active_rerank_rows={(int(active_mask.sum()) if active_mask is not None else len(cand_df)):,} | "
        f"mols={n_mol:,} | spectra={len(spec_df):,} | device={resolved_dev_str} | allow_external={allow_external}"
    )

    ranker_spectra = _prepare_ranker_spectra(spec_df, dm_to_id) if (ranker_ckpts or flare_ckpts) else None

    summary: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": resolved_dev_str,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision": "float32 (allow_tf32=False, autocast=False)",
        "allow_external": bool(allow_external),
        "dev_locked_path": str(Path(dev_locked_path).resolve()) if dev_locked_path else None,
        "datasets": sorted(cand_ds),
        "rows": int(len(cand_df)),
        "molecules": int(n_mol),
        "spectra": int(len(spec_df)),
        "unique_smiles": int(cand_df["smiles"].fillna("").astype(str).nunique()),
        "shortlist_only": bool(eff_shortlist_only),
        "in_shortlist_dir": str(Path(in_shortlist_dir).resolve()) if in_shortlist_dir is not None else None,
        "flare_strip_stereo": bool(flare_strip_stereo),
        "flare_instrument_override": validate_instrument_override(flare_instrument_override),
        "flare_also_unknown_inst": bool(flare_also_unknown_inst),
        "flare_also_inst_overrides": parse_extra_inst_overrides(flare_also_inst_overrides, base_override=flare_instrument_override),
        "ranker_instrument_override": validate_instrument_override(ranker_instrument_override),
        "ranker_also_inst_overrides": parse_extra_inst_overrides(ranker_also_inst_overrides, base_override=ranker_instrument_override),
        "active_rows": int(active_mask.sum()) if active_mask is not None else int(len(cand_df)),
        "adduct_coverage": dict(adduct_cov),
        "outputs": {},
    }

    if ranker_ckpts:
        assert ranker_spectra is not None
        _, rk_sum = infer_rankers(
            cand_df, row_mol, n_mol, ranker_spectra, ranker_ckpts, out_dir,
            device_str=resolved_dev_str,
            workers=workers,
            threads=threads,
            keys_per_chunk=ranker_keys_per_chunk,
            instrument_override=ranker_instrument_override,
            also_inst_overrides=ranker_also_inst_overrides,
        )
        summary["outputs"]["ranker"] = rk_sum
        _free_mem()

    if flare_ckpts:
        assert ranker_spectra is not None
        _, fl_sum = infer_flares(
            cand_df, row_mol, n_mol, ranker_spectra, flare_ckpts, out_dir,
            active_mask=active_mask,
            device=device,
            strip_stereo=bool(flare_strip_stereo),
            instrument_override=flare_instrument_override,
            also_unknown_inst=bool(flare_also_unknown_inst),
            also_inst_overrides=flare_also_inst_overrides,
            spec_batch_size=flare_spec_batch_size,
            mol_batch_size=flare_mol_batch_size,
            chunk_smis=flare_chunk_smis,
            workers=workers,
        )
        summary["outputs"]["flare"] = fl_sum
        _free_mem()

    # Release ranker_spectra before GLACIER simulation to maximize available RAM on Colab
    ranker_spectra = None
    _free_mem()

    if glacier_pos_ckpts or glacier_neg_ckpts:
        eff_gl_workers = max(1, min(int(glacier_score_workers), int(workers)))
        _, gl_sum = infer_glaciers(
            cand_df, spec_df, row_mol, n_mol, glacier_pos_ckpts, glacier_neg_ckpts, out_dir,
            active_mask=active_mask,
            device_str=resolved_dev_str,
            batch_size=glacier_batch_size,
            score_workers=eff_gl_workers,
            threads=threads or 4,
            score_pos_mh=score_pos_mh,
            gnps_35ev=gnps_35ev,
        )
        summary["outputs"]["glacier"] = gl_sum
        _free_mem()

    summary["total_s"] = round(time.monotonic() - t_all, 2)
    sum_path = out_dir / "inference_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")
    log(f"[infer_v3] ALL DONE in {summary['total_s']}s -> {sum_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict-FP32 v3 Bundle Inference (Ranker v3, FLARE v3, GLACIER v3)")
    ap.add_argument("--candidates", required=True, help="Input candidates parquet")
    ap.add_argument("--spectra", required=True, help="Input spectra parquet")
    ap.add_argument("--out-dir", required=True, help="Output directory for score parquets + inference_summary.json")
    ap.add_argument("--ranker", action="append", default=[], help="TAG=/path/to/ranker.pt (repeatable)")
    ap.add_argument("--flare", action="append", default=[], help="TAG=/path/to/flare.pt (repeatable)")
    ap.add_argument("--glacier-pos", action="append", default=[], help="TAG=/path/to/glacier_pos.pt (repeatable)")
    ap.add_argument("--glacier-neg", action="append", default=[], help="TAG=/path/to/glacier_neg.pt (repeatable)")
    ap.add_argument("--allow-external", action="store_true", help="Explicitly unlock external CASMI inference (requires --dev-locked)")
    ap.add_argument("--dev-locked", default=None, help="Path to SHA-256-sealed dev_locked_v3.json (required with --allow-external)")
    ap.add_argument("--remote-dev-locked", action="store_true", help="Remote Colab mode: verify requested checkpoints against dev_locked_v3.json SHA-256 allowlist without checking host paths")
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
    ap.add_argument("--shortlist-only", "--shortlist-only-rerankers", dest="shortlist_only", action="store_true", help="Score FLARE/GLACIER only on rows where in_shortlist==True (Ranker still scores ALL rows)")
    ap.add_argument("--in-shortlist-dir", default=None, help="Optional SETRANK_DEV_CACHE directory (or mask parquet) supplying aligned in_shortlist column")
    ap.add_argument("--gnps-35ev", action="store_true", help="Use 35 eV fallback on gnps_timstof_stress for GLACIER (matching Wave D dev cache)")
    ap.add_argument("--no-pos-mh", action="store_true", help="Skip pos_mode='mh' scoring for GLACIER pos checkpoints")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--glacier-score-workers", type=int, default=4, help="Cap multiprocessing workers for GLACIER routed_cosines (default: 4, prevents CUDA spawn RAM spikes)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--flare-spec-batch-size", type=int, default=256)
    ap.add_argument("--flare-mol-batch-size", type=int, default=256)
    ap.add_argument("--flare-chunk-smis", type=int, default=32768)
    ap.add_argument("--flare-strip-stereo", action="store_true", help="Strip candidate SMILES stereochemistry before FLARE graph featurization")
    ap.add_argument("--flare-instrument-override", default=None, choices=VALID_INSTRUMENT_OVERRIDES, help="Override query instrument for FLARE spectrum encoder & MoleculeConditioner (global or targeted src->dst)")
    ap.add_argument("--flare-also-unknown-inst", action="store_true", help="In the SAME FLARE pass (sharing graphs), also score instrument='unknown' into flare_{tag}_unkinst_* columns")
    ap.add_argument("--flare-also-inst-overrides", default="", help="Comma-separated extra FLARE instrument overrides (e.g. timsTOF->QTOF,timsTOF->unknown) scored in the SAME graph pass")
    ap.add_argument("--ranker-instrument-override", default=None, choices=VALID_INSTRUMENT_OVERRIDES, help="Override query instrument for Ranker spectrum encoder (global or targeted src->dst)")
    ap.add_argument("--ranker-also-inst-overrides", default="", help="Comma-separated extra Ranker instrument overrides (e.g. timsTOF->QTOF,timsTOF->unknown) scored in the SAME fingerprint pass")
    ap.add_argument("--glacier-batch-size", type=int, default=64)
    ap.add_argument("--ranker-keys-per-chunk", type=int, default=contrastive.KEYS_PER_CHUNK)
    args = ap.parse_args()

    run_v3_inference(
        Path(args.candidates),
        Path(args.spectra),
        Path(args.out_dir),
        ranker_ckpts=parse_tag_paths(args.ranker, "--ranker"),
        flare_ckpts=parse_tag_paths(args.flare, "--flare"),
        glacier_pos_ckpts=parse_tag_paths(args.glacier_pos, "--glacier-pos"),
        glacier_neg_ckpts=parse_tag_paths(args.glacier_neg, "--glacier-neg"),
        allow_external=bool(args.allow_external),
        dev_locked_path=Path(args.dev_locked) if args.dev_locked else None,
        verify_locked_local_paths=not bool(args.remote_dev_locked),
        device_str=args.device,
        shortlist_only=bool(args.shortlist_only),
        in_shortlist_dir=Path(args.in_shortlist_dir) if args.in_shortlist_dir else None,
        gnps_35ev=bool(args.gnps_35ev),
        score_pos_mh=not bool(args.no_pos_mh),
        workers=int(args.workers),
        glacier_score_workers=int(args.glacier_score_workers),
        threads=args.threads,
        flare_spec_batch_size=int(args.flare_spec_batch_size),
        flare_mol_batch_size=int(args.flare_mol_batch_size),
        flare_chunk_smis=int(args.flare_chunk_smis),
        flare_strip_stereo=bool(args.flare_strip_stereo),
        flare_instrument_override=args.flare_instrument_override,
        flare_also_unknown_inst=bool(args.flare_also_unknown_inst),
        flare_also_inst_overrides=args.flare_also_inst_overrides,
        ranker_instrument_override=args.ranker_instrument_override,
        ranker_also_inst_overrides=args.ranker_also_inst_overrides,
        glacier_batch_size=int(args.glacier_batch_size),
        ranker_keys_per_chunk=int(args.ranker_keys_per_chunk),
    )


if __name__ == "__main__":
    main()
