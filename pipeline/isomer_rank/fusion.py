"""Spectral channel fusion (`FLARE v1/v2`, `ICEBERG`, `combiner_v2`, `APRIOR`, `ListNet`, `meta_reranker`),
final candidate ordering, tie-breaking, and `ranked.parquet`/`molecules.parquet` writing for `isomer_rank`.

Zero imports from `pipeline.results.*` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_rank.stage import quantiles
from pipeline.formula_to_isomer.index import git_commit
from pipeline.isomer_rank import combiner, library_match, score, scorers, shortlist
from pipeline.isomer_rank import weights as W

MAX_GUESSES = 25  # the competition's limit; pipeline/submission.py writes the first 25 rows of each molecule
SOURCE = "index"
STATUSES = {
    "ranked": "at least one candidate: its candidates in the stage's order",
    "fallback": "no candidate (the isomer stage's status says why): the submission writes the fallback guess",
}
RANKED_SCHEMA = pa.schema([
    ("molecule_id", pa.string()), ("rank", pa.int32()), ("key", pa.string()), ("smiles", pa.string()),
    ("formula_key", pa.uint64()), ("formula_rank", pa.int32()), ("score", pa.float64()), ("prior", pa.float64()),
    ("formula", pa.float64()), ("spectral", pa.float64()), ("fragment", pa.float64()), ("analogue", pa.float64()),
    ("library_cosine", pa.float64()), ("library_spectra", pa.int32()), ("promoted", pa.bool_()), ("source", pa.string()),
    ("simulated", pa.float64()),
])
# schemas of outputs written before ranked/v3, read with the missing columns null
RANKED_SCHEMA_V1 = pa.schema([f for f in RANKED_SCHEMA if f.name not in ("fragment", "analogue", "simulated")])
RANKED_SCHEMA_V2_EVIDENCE = pa.schema([f for f in RANKED_SCHEMA if f.name != "simulated"])
RANKED_SCHEMA_V2_SIMULATED = pa.schema([f for f in RANKED_SCHEMA if f.name not in ("fragment", "analogue")])
MOLECULE_SCHEMA = pa.schema([
    ("molecule_id", pa.string()), ("isomer_status", pa.string()), ("status", pa.string()), ("n_spectra", pa.int32()),
    ("n_candidates", pa.int64()), ("n_with_reference", pa.int64()), ("n_promoted", pa.int32()), ("n_guesses", pa.int32()),
])


C3_KEEP_SP_BASE = False  # set by validate_fusion_options; off = no extra array kept alive (bit-exact allocation path)
_MASS_VNP_CACHE_TLS = threading.local()


def set_active_mass_vnp_cache(cache: dict[str, Any] | None) -> None:
    """Bind or clear the per-run opt-in model/anchor cache for `mass_vnp` (None when OFF)."""
    _MASS_VNP_CACHE_TLS.cache = cache


_MASS_VNP_ANCHOR_KEYS = ("raw_fiora_v2_short", "cv2_pre_w13c1_sp_short")


def cleanup_mass_vnp_after_mode(eff_mc: dict[str, Any] | None) -> None:
    """Clear thread-local cache & heavy model refs after one mode while keeping lightweight DB anchor arrays
    (`raw_fiora_v2_short`, `cv2_pre_w13c1_sp_short`) intact for any subsequent `extra_hides` mode sharing `fctx`."""
    set_active_mass_vnp_cache(None)
    if eff_mc is not None:
        for k in [k for k in list(eff_mc.keys()) if k not in _MASS_VNP_ANCHOR_KEYS]:
            eff_mc.pop(k, None)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_active_mass_vnp_cache() -> dict[str, Any] | None:
    """Return the active per-run `mass_vnp` cache for the current thread, or None when OFF."""
    return getattr(_MASS_VNP_CACHE_TLS, "cache", None)


def validate_fusion_options(
    *,
    weights,
    meta_reranker,
    flare_checkpoint,
    flare_weight: float,
    flare_scale: float,
    flare_renorm: float,
    flare_mode: str,
    flare_scores,
    flare_v2_checkpoint,
    flare_v2_weight: float,
    flare_v2_scale: float,
    flare_adduct_weights: str | None,
    flare_v2_adduct_weights: str | None,
    flare_strip_stereo: bool = False,
    flare_instrument_override: str | None = None,
    flare_v2_scores,
    flare_cache=None,
    spectral_combiner_v2,
    aprior_model,
    aprior_weight: float | None,
    iceberg_checkpoint,
    iceberg_mode: str,
    iceberg_weight: float,
    iceberg_scale: float,
    iceberg_instrument: str,
    iceberg_metric: str,
    iceberg_entropy_weight: float,
    iceberg_energy_match: bool,
    iceberg_null_energy: str,
    iceberg_max_nodes: int,
    iceberg_simulations,
    iceberg_cache,
    iceberg_scores,
    listnet_model,
    c3_placer_config=None,
    multispec_pool_mode: str = "linear",
    mass_vnp_dir=None,
    mass_vnp_mode=None,
) -> dict[str, Any]:
    """Validate and load optional fusion artifacts (`meta_reranker`, `FLARE`, `combiner_v2`, `APRIOR`, `ICEBERG`, `ListNet`)."""
    global C3_KEEP_SP_BASE
    C3_KEEP_SP_BASE = bool(c3_placer_config)  # per run: the W13-C1 scorer keeps its pre-blend sp only for the placer
    mass_vnp_cache: dict[str, Any] | None = {} if mass_vnp_dir is not None else None
    set_active_mass_vnp_cache(mass_vnp_cache)
    from pipeline.isomer_rank.contrastive import lse_v1_params

    mp_mode = str(lse_v1_params(multispec_pool_mode)["mode"])
    meta_reranker_cfg = None
    meta_reranker_sha = None
    meta_reranker_path = None
    if meta_reranker is not None:
        from pipeline.isomer_rank import meta_reranker as MR
        meta_reranker_path = Path(meta_reranker)
        meta_reranker_cfg, meta_reranker_sha = MR.load_config(meta_reranker_path)

    for _fn, _fv, _lo, _hi in (
        ("flare_weight", flare_weight, 0.0, 1.0),
        ("flare_scale", flare_scale, 0.0, float("inf")),
        ("flare_renorm", flare_renorm, 0.0, float("inf")),
    ):
        if isinstance(_fv, (bool, np.bool_)):
            raise ValueError(f"{_fn} {_fv!r}: boolean is not allowed")
        try:
            _ff = float(_fv)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{_fn} {_fv!r}: must be a finite float") from exc
        if not np.isfinite(_ff) or not (_lo < _ff <= _hi):
            rng_txt = "(0, 1]" if np.isfinite(_hi) else "> 0"
            raise ValueError(f"{_fn} {_fv!r}: must be a finite float {rng_txt}")
    if isinstance(flare_cache, (bool, np.bool_)) and bool(flare_cache):
        raise ValueError("flare_cache=True is invalid; pass None, False/'off'/'none', or a directory path")
    if flare_mode not in ("combined", "maxsim"):
        raise ValueError(f"flare_mode {flare_mode!r}: one of ('combined', 'maxsim')")
    if flare_checkpoint is not None and flare_scores is not None:
        raise ValueError("pass either flare_checkpoint or flare_scores, not both")
    if flare_checkpoint is not None and not Path(flare_checkpoint).is_file():
        raise FileNotFoundError(f"{flare_checkpoint}: FLARE checkpoint file does not exist")
    if flare_scores is not None and not Path(flare_scores).is_file():
        raise FileNotFoundError(f"{flare_scores}: precomputed FLARE scores file does not exist")
    if flare_v2_checkpoint is not None and flare_v2_scores is not None:
        raise ValueError("pass either flare_v2_checkpoint or flare_v2_scores, not both")
    if flare_v2_checkpoint is not None and not Path(flare_v2_checkpoint).is_file():
        raise FileNotFoundError(f"{flare_v2_checkpoint}: FLARE v2 checkpoint file does not exist")
    if flare_v2_scores is not None and not Path(flare_v2_scores).is_file():
        raise FileNotFoundError(f"{flare_v2_scores}: precomputed FLARE v2 scores file does not exist")
    for _f2n, _f2v, _f2lo, _f2hi, _f2strict in (
        ("flare_v2_weight", flare_v2_weight, 0.0, 1.0, False),
        ("flare_v2_scale", flare_v2_scale, 0.0, float("inf"), True),
    ):
        if isinstance(_f2v, (bool, np.bool_)):
            raise ValueError(f"{_f2n} {_f2v!r}: boolean is not allowed")
        try:
            _f2f = float(_f2v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{_f2n} {_f2v!r}: must be a finite float") from exc
        if not np.isfinite(_f2f) or ((_f2f <= _f2lo) if _f2strict else (_f2f < _f2lo)) or _f2f > _f2hi:
            raise ValueError(f"{_f2n} {_f2v!r}: out of range")
    if flare_adduct_weights is not None:
        from pipeline.isomer_rank.contrastive import resolve_adduct_weights
        resolve_adduct_weights(flare_adduct_weights)
    if flare_v2_adduct_weights is not None:
        from pipeline.isomer_rank.contrastive import resolve_adduct_weights
        resolve_adduct_weights(flare_v2_adduct_weights)
    if not isinstance(flare_strip_stereo, (bool, np.bool_)):
        raise ValueError(f"flare_strip_stereo {flare_strip_stereo!r}: boolean required")
    if flare_instrument_override is not None:
        from pipeline.flare.scorer import FLARE_INSTRUMENTS
        if str(flare_instrument_override) not in FLARE_INSTRUMENTS:
            raise ValueError(f"flare_instrument_override {flare_instrument_override!r}: one of {FLARE_INSTRUMENTS}")
    use_flare_v1 = (flare_checkpoint is not None) or (flare_scores is not None)
    use_flare_v2 = (flare_v2_checkpoint is not None) or (flare_v2_scores is not None)
    use_flare = use_flare_v1 or use_flare_v2
    if not use_flare and (
        float(flare_weight) != 0.50
        or float(flare_scale) != 1.7380
        or float(flare_renorm) != 1.1110
        or flare_mode != "combined"
        or flare_adduct_weights is not None
        or bool(flare_strip_stereo)
        or flare_instrument_override is not None
    ):
        raise ValueError(
            "flare_weight/flare_scale/flare_renorm/flare_mode/flare_adduct_weights/"
            "flare_strip_stereo/flare_instrument_override require flare_checkpoint or flare_scores"
        )
    if not use_flare_v2 and (
        float(flare_v2_weight) != 0.50
        or float(flare_v2_scale) != 1.0
        or flare_v2_adduct_weights is not None
    ):
        raise ValueError("flare_v2_weight/flare_v2_scale/flare_v2_adduct_weights require flare_v2_checkpoint or flare_v2_scores")

    combiner_v2_cfg = None
    combiner_v2_sha = None
    combiner_v2_path = None
    if spectral_combiner_v2 is not None:
        from pipeline.isomer_rank import spectral_combiner_v2 as scv2
        combiner_v2_path = Path(spectral_combiner_v2)
        combiner_v2_cfg, combiner_v2_sha = scv2.load_config(combiner_v2_path)

    aprior_obj = None
    if aprior_weight is not None:
        if isinstance(aprior_weight, (bool, np.bool_)):
            raise ValueError(f"aprior_weight {aprior_weight!r}: boolean is not allowed")
        try:
            aprior_weight_f = float(aprior_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"aprior_weight {aprior_weight!r}: must be a finite float >= 0") from exc
        if not np.isfinite(aprior_weight_f) or aprior_weight_f < 0.0:
            raise ValueError(f"aprior_weight {aprior_weight!r}: must be a finite float >= 0")
        aprior_weight = aprior_weight_f
    if aprior_model is not None:
        from pipeline.aprior.model import ApriorGBDTModel
        aprior_obj = ApriorGBDTModel.load(aprior_model)
        if combiner_v2_cfg is None and (aprior_weight is None or float(aprior_weight) <= 0.0):
            raise ValueError("aprior_model without spectral_combiner_v2 requires aprior_weight > 0")
    elif aprior_weight is not None:
        if not (combiner_v2_cfg is not None and float(aprior_weight) == 0.0):
            raise ValueError("aprior_weight requires aprior_model (except --aprior-weight 0 override with --spectral-combiner-v2)")

    if iceberg_mode not in ("ensemble", "backfill", "replace"):
        raise ValueError(f"iceberg_mode {iceberg_mode!r}: one of ('ensemble', 'backfill', 'replace')")
    if iceberg_instrument not in ("timsTOF", "Orbitrap", "QTOF", "auto"):
        raise ValueError(f"iceberg_instrument {iceberg_instrument!r}: one of ('timsTOF', 'Orbitrap', 'QTOF', 'auto')")
    if iceberg_metric not in ("hybrid", "cosine", "entropy"):
        raise ValueError(f"iceberg_metric {iceberg_metric!r}: one of ('hybrid', 'cosine', 'entropy')")
    if iceberg_null_energy not in ("35ev", "merge204060"):
        raise ValueError(f"iceberg_null_energy {iceberg_null_energy!r}: one of ('35ev', 'merge204060')")
    if isinstance(iceberg_max_nodes, (bool, np.bool_)) or not isinstance(iceberg_max_nodes, (int, np.integer)) or int(iceberg_max_nodes) < 1:
        raise ValueError(f"iceberg_max_nodes {iceberg_max_nodes!r}: integer >= 1")
    for _in, _iv, _ilo, _ihi, _istrict in (
        ("iceberg_weight", iceberg_weight, 0.0, 1.0, True),
        ("iceberg_scale", iceberg_scale, 0.0, float("inf"), True),
        ("iceberg_entropy_weight", iceberg_entropy_weight, 0.0, 1.0, False),
    ):
        if isinstance(_iv, (bool, np.bool_)):
            raise ValueError(f"{_in} {_iv!r}: boolean is not allowed")
        try:
            _if = float(_iv)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{_in} {_iv!r}: must be a finite float") from exc
        if not np.isfinite(_if) or ((_if <= _ilo) if _istrict else (_if < _ilo)) or _if > _ihi:
            raise ValueError(f"{_in} {_iv!r}: out of range")
    if iceberg_checkpoint is not None and iceberg_scores is not None:
        raise ValueError("pass either iceberg_checkpoint or iceberg_scores, not both")
    if iceberg_checkpoint is not None and not Path(iceberg_checkpoint).is_file():
        raise FileNotFoundError(f"{iceberg_checkpoint}: ICEBERG checkpoint file does not exist")
    if iceberg_scores is not None and not Path(iceberg_scores).is_file():
        raise FileNotFoundError(f"{iceberg_scores}: precomputed ICEBERG scores file does not exist")
    if not bool(iceberg_energy_match) and iceberg_null_energy != "35ev":
        raise ValueError(f"iceberg_null_energy={iceberg_null_energy!r} requires iceberg_energy_match=True")
    use_iceberg = (iceberg_checkpoint is not None) or (iceberg_scores is not None)
    if not use_iceberg and (
        iceberg_mode != "ensemble"
        or float(iceberg_weight) != 0.35
        or float(iceberg_scale) != 1.0
        or iceberg_instrument != "timsTOF"
        or iceberg_metric != "hybrid"
        or float(iceberg_entropy_weight) != 0.5
        or bool(iceberg_energy_match)
        or iceberg_null_energy != "35ev"
        or int(iceberg_max_nodes) != 100
        or iceberg_simulations is not None
        or iceberg_cache is not None
    ):
        raise ValueError("iceberg_* options require iceberg_checkpoint or iceberg_scores")

    listnet_cfg: dict | None = None
    listnet_source: str | None = None
    listnet_ranker_override: dict | None = None
    eff_weights = weights
    if listnet_model is not None:
        lm_str = str(listnet_model)
        lm_path = Path(lm_str)
        if lm_path.is_file():
            raw_lm = json.loads(lm_path.read_text())
            listnet_source = str(lm_path.resolve())
            if eff_weights is None and lm_path.stem in W.COMBINER and W.COMBINER[lm_path.stem] == raw_lm:
                eff_weights = lm_path.stem
            elif eff_weights is None and raw_lm.get("ranker_files"):
                listnet_ranker_override = {
                    "ranker_files": list(raw_lm["ranker_files"]),
                    "ranker_sha256s": list(raw_lm["ranker_sha256s"]),
                    "ranker_sha256": str(raw_lm["ranker_sha256"]),
                    "ranker_combine": str(raw_lm.get("ranker_combine", "mean")),
                    **({"ranker_scales": list(raw_lm["ranker_scales"])} if "ranker_scales" in raw_lm else {}),
                }
        elif lm_str in W.COMBINER and "listnet" in W.COMBINER[lm_str]:
            raw_lm = W.COMBINER[lm_str]
            listnet_source = f"weight_sets/{lm_str}.json"
            if eff_weights is None:
                eff_weights = lm_str
        else:
            raise FileNotFoundError(f"{listnet_model}: listnet_model file or shipped ListNet set not found")
        listnet_cfg = raw_lm["listnet"] if "listnet" in raw_lm else raw_lm
        if not isinstance(listnet_cfg, dict) or "params" not in listnet_cfg:
            raise ValueError(f"{listnet_model}: invalid listnet_model JSON (missing 'params' block)")
    elif isinstance(eff_weights, str) and eff_weights in W.COMBINER and "listnet" in W.COMBINER[eff_weights]:
        listnet_cfg = W.COMBINER[eff_weights]["listnet"]
        listnet_source = f"weight_sets/{eff_weights}.json"

    return {
        "weights": eff_weights,
        "meta_reranker_cfg": meta_reranker_cfg,
        "meta_reranker_sha": meta_reranker_sha,
        "meta_reranker_path": meta_reranker_path,
        "use_flare_v1": use_flare_v1,
        "use_flare_v2": use_flare_v2,
        "use_flare": use_flare,
        "combiner_v2_cfg": combiner_v2_cfg,
        "combiner_v2_sha": combiner_v2_sha,
        "combiner_v2_path": combiner_v2_path,
        "aprior_obj": aprior_obj,
        "aprior_weight": aprior_weight,
        "use_iceberg": use_iceberg,
        "listnet_cfg": listnet_cfg,
        "listnet_source": listnet_source,
        "listnet_ranker_override": listnet_ranker_override,
        "multispec_pool_mode": mp_mode,
        "_mass_vnp_cache": mass_vnp_cache,
    }


def validate_fusion_against_cfg(
    fctx: dict[str, Any],
    cfg: combiner.Configuration,
    *,
    library_mode: str,
    eff_e180_policy: str,
    flare_mode: str,
    flare_adduct_weights: str | None,
    flare_v2_adduct_weights: str | None,
    subformula_ranker_file=None,
    subformula_ranker_external_active: bool = False,
    subformula_ranker_h1_frac: float = 0.0,
    w13c1_extra_checkpoints=None,
) -> combiner.Configuration:
    """Validate fusion artifacts against the resolved weight-set `Configuration` and apply any ListNet ranker override."""
    meta_reranker_cfg = fctx["meta_reranker_cfg"]
    listnet_cfg = fctx["listnet_cfg"]
    combiner_v2_cfg = fctx["combiner_v2_cfg"]
    aprior_obj = fctx["aprior_obj"]
    aprior_weight = fctx["aprior_weight"]
    use_flare_v1 = fctx["use_flare_v1"]
    use_flare_v2 = fctx["use_flare_v2"]
    use_flare = fctx["use_flare"]
    use_iceberg = fctx["use_iceberg"]

    if meta_reranker_cfg is not None:
        if listnet_cfg is not None:
            raise ValueError("meta_reranker cannot be combined with listnet_model")
        if library_mode == "continuous":
            raise ValueError("meta_reranker cannot be combined with library_mode='continuous' (continuous lib_bonus would enter base_sp_short)")
        if "cosine" not in cfg.scorers or cfg.shortlist is None:
            raise ValueError(f"meta_reranker requires a shortlist weight set with the ranker cosine scorer (got {cfg.name!r})")
    if eff_e180_policy == "high_gate" and library_mode == "legacy" and listnet_cfg is None:
        raise ValueError("--e180-library-policy high_gate requires --library-mode fragment_max or continuous (legacy library_cosines does not support per-candidate min_matched_peaks)")
    if fctx["listnet_ranker_override"] is not None and "cosine" in cfg.scorers and cfg.ranker is not None:
        cfg = replace(cfg, ranker={**cfg.ranker, **fctx["listnet_ranker_override"]})
    if use_flare and "cosine" not in cfg.scorers:
        raise ValueError(f"FLARE requires a set with the ranker cosine scorer; {cfg.name!r} has none")
    if use_flare and listnet_cfg is not None:
        raise ValueError("FLARE blending cannot be combined with listnet_model (ListNet replaces the linear combiner score)")
    if use_iceberg and ("glacier" not in cfg.scorers or cfg.glacier is None):
        raise ValueError(f"ICEBERG requires a set with the glacier scorer (c > 0); {cfg.name!r} has none")
    if use_iceberg and listnet_cfg is not None:
        raise ValueError("ICEBERG blending cannot be combined with listnet_model (ListNet replaces the linear combiner score)")
    if combiner_v2_cfg is not None:
        if listnet_cfg is not None:
            raise ValueError("spectral_combiner_v2 cannot be combined with listnet_model")
        if "cosine" not in cfg.scorers or cfg.shortlist is None:
            raise ValueError(f"spectral_combiner_v2 requires a shortlist weight set with the ranker cosine scorer (got {cfg.name!r})")
        eff_cv2_ap_w = float(combiner_v2_cfg.get("aprior_weight", 0.0)) if aprior_weight is None else float(aprior_weight)
        if eff_cv2_ap_w > 0.0 and aprior_obj is None:
            raise ValueError(
                f"spectral_combiner_v2 specifies aprior_weight={eff_cv2_ap_w}, but --aprior-model was not provided "
                "(pass --aprior-model FILE or explicitly override --aprior-weight 0)"
            )

        def _ch_has_pos_weight(ch_name: str) -> bool:
            if ch_name not in combiner_v2_cfg["channels"]:
                return False
            if float(combiner_v2_cfg["global_weights"].get(ch_name, 0.0)) > 0.0:
                return True
            return any(float(rw.get(ch_name, 0.0)) > 0.0 for rw in combiner_v2_cfg["regime_weights"].values())

        if _ch_has_pos_weight("flare_v1") and not use_flare_v1:
            raise ValueError("spectral_combiner_v2 assigns positive weight to 'flare_v1', but neither --flare-checkpoint nor --flare-scores was provided")
        if _ch_has_pos_weight("flare_v2") and not use_flare_v2:
            raise ValueError("spectral_combiner_v2 assigns positive weight to 'flare_v2', but neither --flare-v2-checkpoint nor --flare-v2-scores was provided")
        if _ch_has_pos_weight("glacier") and ("glacier" not in cfg.scorers or cfg.glacier is None):
            raise ValueError(f"spectral_combiner_v2 assigns positive weight to 'glacier', but weight set {cfg.name!r} has no glacier scorer")
        if (_ch_has_pos_weight("iceberg") or bool(combiner_v2_cfg.get("iceberg_backfill_into_glacier", False))) and not use_iceberg:
            raise ValueError("spectral_combiner_v2 requires ICEBERG (channel or backfill), but neither --iceberg-checkpoint nor --iceberg-scores was provided")
        if _ch_has_pos_weight("subformula_ranker"):
            if subformula_ranker_file is None:
                raise ValueError(
                    "spectral_combiner_v2 assigns positive weight to 'subformula_ranker', "
                    "but --subformula-ranker-file was not provided"
                )
            if not Path(subformula_ranker_file).is_file():
                raise FileNotFoundError(f"{subformula_ranker_file}: Subformula-Ranker checkpoint file does not exist")
            if subformula_ranker_external_active:
                raise ValueError(
                    "spectral_combiner_v2 already includes 'subformula_ranker'; cannot also enable "
                    "external subformula_ranker_weight / w13c1_weight / conditional T08 blend (would double-blend)"
                )
            if abs(float(subformula_ranker_h1_frac)) > 1e-12:
                raise ValueError(
                    f"spectral_combiner_v2 'subformula_ranker' channel uses pure Head-2 (h2); "
                    f"expected subformula_ranker_h1_frac=0.0, got {subformula_ranker_h1_frac}"
                )
            if w13c1_extra_checkpoints and any(str(p).strip() for p in w13c1_extra_checkpoints):
                raise ValueError(
                    "spectral_combiner_v2 'subformula_ranker' channel uses raw single-checkpoint logits; "
                    "w13c1_extra_checkpoints is not supported inside combiner_v2"
                )
        if ("flare_v1" in combiner_v2_cfg["channels"] or "flare_v2" in combiner_v2_cfg["channels"]) and flare_mode != combiner_v2_cfg["flare_mode"]:
            raise ValueError(f"flare_mode={flare_mode!r} does not match spectral_combiner_v2 flare_mode={combiner_v2_cfg['flare_mode']!r}")
        if (
            "flare_v1" in combiner_v2_cfg["channels"]
            and flare_adduct_weights is not None
            and flare_adduct_weights != combiner_v2_cfg["flare_v1_adduct_weights"]
        ):
            raise ValueError(
                f"flare_adduct_weights={flare_adduct_weights!r} does not match spectral_combiner_v2 "
                f"flare_v1_adduct_weights={combiner_v2_cfg['flare_v1_adduct_weights']!r}"
            )
        if (
            "flare_v2" in combiner_v2_cfg["channels"]
            and flare_v2_adduct_weights is not None
            and flare_v2_adduct_weights != combiner_v2_cfg["flare_v2_adduct_weights"]
        ):
            raise ValueError(
                f"flare_v2_adduct_weights={flare_v2_adduct_weights!r} does not match spectral_combiner_v2 "
                f"flare_v2_adduct_weights={combiner_v2_cfg['flare_v2_adduct_weights']!r}"
            )
    if aprior_obj is not None and listnet_cfg is not None:
        raise ValueError("aprior_model cannot be combined with listnet_model")
    from pipeline.isomer_rank.contrastive import lse_v1_params

    mp = lse_v1_params(fctx.get("multispec_pool_mode"))
    if mp["active"] and cfg.ranker is not None:
        cfg = replace(
            cfg,
            ranker={
                **cfg.ranker,
                "adduct_weights": mp["adduct_weights"],
                "adduct_weights_table": None,
                "lse_tau": mp["ens4_tau"],
                "unknown_adduct_weight": mp["unknown_adduct_weight"],
            },
        )
    return cfg


def apply_custom_overrides(
    cfg: combiner.Configuration,
    *,
    allow_custom_glacier: bool,
    glacier_instrument: str | None,
    glacier,
    allow_custom_ranker: bool,
    cosines,
    ranker_combine: str | None,
) -> tuple[combiner.Configuration, object]:
    """Apply dev-only custom GLACIER or ranker checkpoint overrides onto `cfg`."""
    from pipeline.formula_rank.stage import sha256

    if allow_custom_glacier or glacier_instrument is not None:
        if "glacier" not in cfg.scorers or cfg.glacier is None:
            raise ValueError(f"custom GLACIER override requires a set with the glacier scorer; {cfg.name!r} has none")
        g_cfg = dict(cfg.glacier)
        if allow_custom_glacier:
            if glacier is None:
                raise ValueError("allow_custom_glacier requires a GLACIER checkpoint path (--glacier)")
            g_cfg["glacier_sha256"] = sha256(Path(glacier))
        if glacier_instrument is not None:
            g_cfg["instrument"] = str(glacier_instrument)
        cfg = replace(cfg, glacier=g_cfg)
        cfg.info["glacier_override"] = {
            "checkpoint": str(glacier) if glacier is not None else None,
            "glacier_sha256": g_cfg["glacier_sha256"],
            "instrument": g_cfg["instrument"],
        }
    if allow_custom_ranker:
        if "cosine" not in cfg.scorers:
            raise ValueError(f"allow_custom_ranker requires a set with the ranker cosine scorer; {cfg.name!r} has none")
        if cosines is None:
            raise ValueError("allow_custom_ranker requires dev cosine cache path(s) via cosines=")
        from pipeline.isomer_rank.cosine_cache import Cache
        c_list = [cosines] if isinstance(cosines, (str, Path)) else list(cosines)
        if not c_list:
            raise ValueError("allow_custom_ranker requires at least one cosine cache path")
        r_cfg = dict(cfg.ranker)
        if len(c_list) == 1:
            c0 = Cache(c_list[0])
            for k in ("ranker_files", "ranker_sha256s", "ranker_combine"):
                r_cfg.pop(k, None)
            r_cfg["ranker_sha256"] = c0.record["ranker"]["sha256"]
            cosines = c_list[0]
        else:
            shas = [Cache(p).record["ranker"]["sha256"] for p in c_list]
            r_cfg.update({
                "ranker_files": [Path(p).name for p in c_list],
                "ranker_sha256s": shas,
                "ranker_sha256": scorers.ensemble_sha256(shas),
                "ranker_combine": ranker_combine or "mean",
            })
            cosines = c_list
        cfg = replace(cfg, ranker=r_cfg)
        cfg.info["ranker_override"] = {"cosines": [str(p) for p in c_list], "ranker_sha256": r_cfg["ranker_sha256"]}
    return cfg, cosines


def score_iceberg_channel(
    *,
    candidates: Path,
    spectra: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    keys,
    short: np.ndarray,
    scores: dict[str, np.ndarray],
    smiles_loader,
    combiner_v2_cfg: dict | None,
    iceberg_checkpoint,
    iceberg_scores,
    iceberg_mode: str,
    iceberg_weight: float,
    iceberg_scale: float,
    iceberg_instrument: str,
    iceberg_metric: str,
    iceberg_entropy_weight: float,
    iceberg_energy_match: bool,
    iceberg_null_energy: str,
    iceberg_max_nodes: int,
    iceberg_simulations,
    iceberg_cache,
    threads: int | None,
    processes: int | None,
    log=print,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run ICEBERG shortlist scoring (or precomputed lookup) and optional blend into `scores['glacier']`."""
    from pipeline.iceberg import scorer as iceberg_scorer

    if iceberg_checkpoint is not None:
        ice_smis = smiles_loader(candidates / "candidates.parquet", rows[short])
        raw_ice, iceberg_info = iceberg_scorer.score_shortlist(
            iceberg_checkpoint, spectra, molecules, mol, short, ice_smis,
            mode=iceberg_mode, glacier_scores=scores["glacier"],
            instrument=iceberg_instrument, metric=iceberg_metric,
            entropy_weight=float(iceberg_entropy_weight),
            energy_match=bool(iceberg_energy_match), null_energy=iceberg_null_energy,
            max_nodes=int(iceberg_max_nodes),
            simulations=iceberg_simulations, cache=iceberg_cache,
            threads=threads, processes=processes, log=log,
        )
    else:
        ice_keys = keys.take(pa.array(short)).to_pylist()
        raw_ice, iceberg_info = iceberg_scorer.lookup_precomputed_scores(
            iceberg_scores, molecules, mol, short, ice_keys, metric=iceberg_metric,
        )
    raw_ice_short = np.asarray(raw_ice, dtype=np.float64)
    if combiner_v2_cfg is None:
        scores["glacier"], ice_blend = iceberg_scorer.blend_with_glacier(
            scores["glacier"], short, raw_ice,
            mode=iceberg_mode, weight=float(iceberg_weight), scale=float(iceberg_scale),
        )
        iceberg_info = {
            **iceberg_info,
            "mode": str(iceberg_mode),
            "weight": float(iceberg_weight),
            "scale": float(iceberg_scale),
            "blend": ice_blend,
        }
    else:
        iceberg_info = {
            **iceberg_info,
            "mode": str(iceberg_mode),
            "weight": float(iceberg_weight),
            "scale": float(iceberg_scale),
            "routed_to_combiner_v2": True,
        }
    return raw_ice_short, iceberg_info


def score_flare_channels(
    *,
    candidates: Path,
    spectra: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    keys,
    short: np.ndarray | None,
    n_mol: int,
    cfg: combiner.Configuration,
    scores: dict[str, np.ndarray],
    ann: np.ndarray,
    col: dict[str, np.ndarray],
    q: float,
    organism,
    spread,
    first,
    without_cosine,
    read_spectra_fn,
    smiles_loader,
    combiner_v2_cfg: dict | None,
    flare_checkpoint,
    flare_scores,
    flare_weight: float,
    flare_scale: float,
    flare_renorm: float,
    flare_mode: str,
    flare_adduct_weights: str | None,
    flare_v2_checkpoint,
    flare_v2_scores,
    flare_v2_weight: float,
    flare_v2_scale: float,
    flare_v2_adduct_weights: str | None,
    flare_strip_stereo: bool = False,
    flare_instrument_override: str | None = None,
    multispec_pool_mode: str = "linear",
    flare_cache=None,
    spectra_sha256: str | None = None,
    threads: int | None = None,
    processes: int | None = None,
    model_cache: dict[str, Any] | None = None,
    log=print,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any], float]:
    """Score FLARE v1/v2 channels on shortlisted candidates and optionally blend into `scores['cosine']`."""
    from pipeline.flare import scorer as flare_scorer

    if short is not None:
        flare_short = short
    else:
        s1_fl = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            cfg.weights["formula"], cfg.lam, q, n_mol, cosine=scores["cosine"], b=cfg.weights["cosine"],
            n_taxa=col["n_taxa"], organism=organism, spread=spread,
        )["score"]
        flare_short = shortlist.rows(mol, s1_fl, col["formula_rank"], shortlist.SIZE, first=first)
        del s1_fl

    default_fl_aw = cfg.ranker.get("adduct_weights_table") if cfg.ranker.get("adduct_weights_table") is not None else cfg.ranker.get("adduct_weights")
    fl1_aw = flare_adduct_weights if flare_adduct_weights is not None else (
        combiner_v2_cfg["flare_v1_adduct_weights"]
        if (combiner_v2_cfg is not None and combiner_v2_cfg.get("flare_v1_adduct_weights") is not None)
        else default_fl_aw
    )
    fl2_aw = flare_v2_adduct_weights if flare_v2_adduct_weights is not None else (
        combiner_v2_cfg["flare_v2_adduct_weights"]
        if (combiner_v2_cfg is not None and combiner_v2_cfg.get("flare_v2_adduct_weights") is not None)
        else fl1_aw
    )
    from pipeline.isomer_rank.contrastive import lse_v1_params

    fl_pool = cfg.ranker.get("pooling") or scorers.POOLING_BEFORE
    mp = lse_v1_params(multispec_pool_mode)
    fl1_lse_tau: float | None = mp["flare_v1_tau"]
    fl2_lse_tau: float | None = mp["flare_v2_tau"]
    if mp["active"]:
        fl1_aw = mp["adduct_weights"]
        fl2_aw = mp["adduct_weights"]
    fl_key_col = "flare_score" if flare_mode == "combined" else "flare_maxsim"
    eff_mc = model_cache if model_cache is not None else get_active_mass_vnp_cache()
    cache_kw = {
        "flare_mode": flare_mode,
        "molecules": molecules,
        "spectra_path": spectra,
        "spectra_sha256": spectra_sha256,
        "cache_dir": flare_cache,
        **({"model_cache": eff_mc} if eff_mc is not None else {}),
    }

    raw_fl_v1_short = None
    raw_fl_v2_short = None
    fl_v1_info = None
    fl_v2_info = None
    if flare_checkpoint is not None and flare_v2_checkpoint is not None:
        fl_spec = read_spectra_fn(spectra, molecules, ranker_columns=True)
        fl_smis = smiles_loader(candidates / "candidates.parquet", rows[flare_short])
        multi_res = flare_scorer.score_shortlist_multi(
            [flare_checkpoint, flare_v2_checkpoint],
            mol, flare_short, fl_smis, fl_spec, n_mol,
            adduct_weights_tables=[fl1_aw, fl2_aw],
            pooling=fl_pool, lse_taus=[fl1_lse_tau, fl2_lse_tau], strip_stereo=bool(flare_strip_stereo),
            instrument_override=flare_instrument_override,
            threads=threads, processes=processes, log=log, **cache_kw,
        )
        raw_fl_v1_short = multi_res[0][fl_key_col]
        raw_fl_v2_short = multi_res[1][fl_key_col]
        fl_v1_info = multi_res[0]["info"]
        fl_v2_info = multi_res[1]["info"]
    else:
        if flare_checkpoint is not None:
            fl_spec = read_spectra_fn(spectra, molecules, ranker_columns=True)
            fl_smis = smiles_loader(candidates / "candidates.parquet", rows[flare_short])
            fl_res = flare_scorer.score_shortlist(
                flare_checkpoint, mol, flare_short, fl_smis, fl_spec, n_mol,
                adduct_weights_table=fl1_aw, pooling=fl_pool, lse_tau=fl1_lse_tau,
                strip_stereo=bool(flare_strip_stereo),
                instrument_override=flare_instrument_override,
                threads=threads, processes=processes, log=log, **cache_kw,
            )
            raw_fl_v1_short = fl_res[fl_key_col]
            fl_v1_info = fl_res["info"]
        elif flare_scores is not None:
            fl_keys = keys.take(pa.array(flare_short)).to_pylist()
            raw_fl_v1_short, fl_v1_info = flare_scorer.lookup_precomputed_scores(
                flare_scores, molecules, mol, flare_short, fl_keys, mode=flare_mode,
            )
        if flare_v2_checkpoint is not None:
            fl_spec = read_spectra_fn(spectra, molecules, ranker_columns=True)
            fl_smis = smiles_loader(candidates / "candidates.parquet", rows[flare_short])
            fl2_res = flare_scorer.score_shortlist(
                flare_v2_checkpoint, mol, flare_short, fl_smis, fl_spec, n_mol,
                adduct_weights_table=fl2_aw, pooling=fl_pool, lse_tau=fl2_lse_tau,
                strip_stereo=bool(flare_strip_stereo),
                instrument_override=flare_instrument_override,
                threads=threads, processes=processes, log=log, **cache_kw,
            )
            raw_fl_v2_short = fl2_res[fl_key_col]
            fl_v2_info = fl2_res["info"]
        elif flare_v2_scores is not None:
            fl_keys = keys.take(pa.array(flare_short)).to_pylist()
            raw_fl_v2_short, fl_v2_info = flare_scorer.lookup_precomputed_scores(
                flare_v2_scores, molecules, mol, flare_short, fl_keys, mode=flare_mode,
            )

    if combiner_v2_cfg is None:
        if raw_fl_v1_short is not None and raw_fl_v2_short is not None:
            raw_fl = flare_scorer.blend_two_flare_scores(
                raw_fl_v1_short, raw_fl_v2_short,
                weight_v2=float(flare_v2_weight), scale_v2=float(flare_v2_scale),
            )
            base_fl_info = {
                **fl_v1_info,
                "flare_v2": fl_v2_info,
                "flare_v2_weight": float(flare_v2_weight),
                "flare_v2_scale": float(flare_v2_scale),
            }
        elif raw_fl_v1_short is not None:
            raw_fl = raw_fl_v1_short
            base_fl_info = fl_v1_info
        else:
            raw_fl = raw_fl_v2_short
            base_fl_info = fl_v2_info
        blended_cos, blend_stats = flare_scorer.blend_shortlist_cosines(
            scores["cosine"], mol, flare_short, raw_fl, n_mol,
            weight=float(flare_weight), scale=float(flare_scale), renorm=float(flare_renorm),
            without_cosine=without_cosine, preserve_shortlist_mean=True,
        )
        scores["cosine"] = blended_cos
        flare_info = {
            **base_fl_info,
            "weight": float(flare_weight),
            "scale": float(flare_scale),
            "renorm": float(flare_renorm),
            "mode": str(flare_mode),
            "blend": blend_stats,
        }
    else:
        base_fl_info = fl_v1_info if fl_v1_info is not None else fl_v2_info
        flare_info = {
            **base_fl_info,
            **({"flare_v2": fl_v2_info} if (fl_v1_info is not None and fl_v2_info is not None) else {}),
            "mode": str(flare_mode),
            "routed_to_combiner_v2": True,
        }

    if fl_v1_info is not None and fl_v2_info is not None:
        if fl_v1_info.get("source") in ("computed_multi_shared_featurize", "cache+computed_multi_shared_featurize"):
            secs = float(fl_v1_info["seconds"])
        else:
            secs = round(float(fl_v1_info["seconds"]) + float(fl_v2_info["seconds"]), 2)
    else:
        secs = flare_info["seconds"]
    return raw_fl_v1_short, raw_fl_v2_short, flare_info, secs


def score_aprior_channel(
    *,
    aprior_obj,
    combiner_v2_cfg: dict | None,
    aprior_weight: float | None,
    candidates: Path,
    rows: np.ndarray,
    mol: np.ndarray,
    short: np.ndarray | None,
    spec: dict,
    n_mol: int,
    smiles_loader,
    processes: int | None,
    log=print,
) -> tuple[np.ndarray | None, dict[str, Any], float]:
    """Score optional APRIOR structure-only ionization prior (shortlist-centered)."""
    eff_ap_w = float(combiner_v2_cfg["aprior_weight"]) if (combiner_v2_cfg is not None and aprior_weight is None) else float(aprior_weight or 0.0)
    if eff_ap_w == 0.0:
        info = {
            "model_path": aprior_obj.source_path,
            "model_sha256": aprior_obj.sha256,
            "weight": 0.0,
            "skipped_zero_weight": True,
            "seconds": 0.0,
        }
        return None, info, 0.0
    from pipeline.aprior import scorer as aprior_scorer

    ap_short = short if short is not None else np.arange(len(mol), dtype=np.int64)
    ap_smis = smiles_loader(candidates / "candidates.parquet", rows[ap_short])
    ap_res = aprior_scorer.score_shortlist(
        aprior_obj, mol, ap_short, ap_smis, spec, n_mol,
        processes=processes or 1, log=log,
    )
    info = {**ap_res["info"], "weight": eff_ap_w}
    return ap_res["aprior_centered"], info, info["seconds"]


def resolve_subformula_ranker_external_opts(opts: dict[str, Any]) -> tuple[float, str, float | None, bool]:
    """Return `(eff_weight, cond_mode, eff_weight_pubchem, external_active)` for Subformula-Ranker."""
    eff_w = float(opts["w13c1_weight"]) if opts.get("w13c1_weight") is not None else float(opts.get("subformula_ranker_weight") or 0.0)
    eff_mode = str(opts.get("w13c1_cond_weight_mode") or "uniform")
    eff_wpub = float(opts["w13c1_weight_pubchem"]) if opts.get("w13c1_weight_pubchem") is not None else None
    active = (
        opts.get("subformula_ranker_file") is not None
        and (eff_w > 0.0 or (eff_mode != "uniform" and eff_wpub is not None and eff_wpub > 0.0))
    )
    return eff_w, eff_mode, eff_wpub, active


def maybe_score_subformula_ranker_for_cv2(
    *,
    combiner_v2_cfg: dict | None,
    opts: dict[str, Any],
    candidates: Path,
    spectra: Path,
    molecules: list[str],
    mol: np.ndarray,
    rows: np.ndarray,
    short: np.ndarray | None,
    n_mol: int,
    s: dict[str, Any],
    read_spectra_fn,
    smiles_loader,
    model_cache: dict[str, Any] | None = None,
    log=print,
) -> tuple[np.ndarray | None, dict[str, Any] | None, float | None]:
    """When `combiner_v2` routes `subformula_ranker` internally with positive weight, score shortlist `h2` before combiner_v2.
    Also records `multispec_pool_mode` and scores opt-in `FIORA-timsTOF v2` for `combiner_v2`'s forward-physics `glacier` slot."""
    from pipeline.isomer_rank.contrastive import lse_v1_params

    mp = lse_v1_params(opts.get("multispec_pool_mode"))
    if mp["active"]:
        s["_multispec_pool_mode"] = mp["mode"]
    eff_mc = model_cache if model_cache is not None else get_active_mass_vnp_cache()
    if combiner_v2_cfg is not None and short is not None and opts.get("fiora_v2_checkpoint") and float(opts.get("fiora_v2_weight") or 0.0) > 0.0:
        from pipeline.fiora_timstof import prod_scorer as fiora_prod

        s["_fiora_v2_pending"] = fiora_prod.score_shortlist_for_glacier_slot(
            candidates=candidates,
            spectra=spectra,
            molecules=molecules,
            mol=mol,
            rows=rows,
            short=short,
            smiles_loader=smiles_loader,
            checkpoint=opts["fiora_v2_checkpoint"],
            weight=float(opts["fiora_v2_weight"]),
            metric=str(opts["fiora_v2_metric"]),
            max_spectra=int(opts["fiora_v2_max_spectra"]),
            model_cache=eff_mc,
        )
    if combiner_v2_cfg is not None and short is not None and opts.get("fiora_g3_checkpoint") and float(opts.get("fiora_g3_weight") or 0.0) > 0.0:
        from pipeline.fiora_g3 import prod_scorer as fg3_prod

        s["_fiora_g3_pending"] = fg3_prod.score_shortlist_fiora_g3(
            candidates=candidates,
            spectra=spectra,
            molecules=molecules,
            mol=mol,
            rows=rows,
            short=short,
            smiles_loader=smiles_loader,
            checkpoint=opts["fiora_g3_checkpoint"],
            weight=float(opts["fiora_g3_weight"]),
            model_cache=eff_mc,
        )
    if combiner_v2_cfg is not None and short is not None and opts.get("extra_forward_spec"):
        from pipeline.extra_forward import runner as ef_runner

        s["_extra_forward_pending"] = ef_runner.score_shortlist_extra_forward(
            candidates=candidates,
            spectra=spectra,
            molecules=molecules,
            mol=mol,
            rows=rows,
            short=short,
            smiles_loader=smiles_loader,
            spec_path=opts["extra_forward_spec"],
            model_cache=eff_mc,
        )
    if combiner_v2_cfg is None or short is None or opts.get("subformula_ranker_file") is None:
        return None, None, None
    sfr_has_pos = float(combiner_v2_cfg["global_weights"].get("subformula_ranker", 0.0)) > 0.0 or any(
        float(rw.get("subformula_ranker", 0.0)) > 0.0 for rw in combiner_v2_cfg["regime_weights"].values()
    )
    if not sfr_has_pos:
        return None, None, None
    from pipeline.subformula_ranker.scorer import score_stage_subformula_ranker_channel

    raw_h2, raw_h1, info, secs = score_stage_subformula_ranker_channel(
        ckpt_path=opts["subformula_ranker_file"],
        extra_ckpt_paths=opts.get("w13c1_extra_checkpoints"),
        candidates_dir=candidates,
        spectra_path=spectra,
        molecules=molecules,
        mol=mol,
        rows=rows,
        short=short,
        n_mol=n_mol,
        read_spectra_fn=read_spectra_fn,
        smiles_loader=smiles_loader,
        per_candidate_formula=bool(opts.get("w13c1_use_per_candidate_formula", False)),
        infer_missing_adduct=bool(opts.get("w13c1_infer_missing_adduct", False)),
        adduct_weights_table=mp["adduct_weights"],
        unknown_adduct_weight=(mp["unknown_adduct_weight"] if mp["active"] else None),
        model_cache=eff_mc,
        log=log,
    )
    h2_full = np.full(len(mol), np.nan, dtype=np.float64)
    h1_full = np.full(len(mol), np.nan, dtype=np.float64)
    h2_full[short] = raw_h2
    h1_full[short] = raw_h1
    s["w13c1_h2"] = h2_full
    s["w13c1_h1_bce"] = h1_full
    return raw_h2, info, secs


def apply_combiner_v2_and_aprior(
    *,
    combiner_v2_cfg: dict | None,
    combiner_v2_path: Path | None,
    combiner_v2_sha: str | None,
    s: dict[str, Any],
    prior: np.ndarray,
    total: np.ndarray,
    mol: np.ndarray,
    short: np.ndarray | None,
    n_mol: int,
    spec: dict,
    scores: dict[str, np.ndarray],
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    raw_subformula_ranker_short: np.ndarray | None = None,
    without_cosine,
    aprior_centered_short: np.ndarray | None,
    aprior_weight: float | None,
    cv2_out: dict[str, Any] | None = None,
    log=print,
) -> tuple[dict[str, Any] | None, float | None]:
    """Apply Wave D Zero-Prior Variance-Locked Spectral Combiner v2 or standalone APRIOR additive offset."""
    if combiner_v2_cfg is not None:
        from pipeline.isomer_rank import spectral_combiner_v2 as scv2

        t_cv2 = time.time()
        assert short is not None and combiner_v2_path is not None
        z_sl = np.zeros(len(short), dtype=np.float64)
        sp_sl = np.nan_to_num(s["spectral"][short], nan=0.0) if s["spectral"] is not None else z_sl
        sim_sl = np.nan_to_num(s["simulated"][short], nan=0.0) if s["simulated"] is not None else z_sl
        frag_sl = np.nan_to_num(s["fragment"][short], nan=0.0) if s["fragment"] is not None else z_sl
        ana_sl = np.nan_to_num(s["analogue"][short], nan=0.0) if s["analogue"] is not None else z_sl
        frag_loss_ana_short = frag_sl + ana_sl
        has_fla_ch = "frag_loss_ana" in combiner_v2_cfg["channels"]
        base_spectral_short = sp_sl + sim_sl + (frag_loss_ana_short if has_fla_ch else 0.0)

        ch_vals: dict[str, np.ndarray] = {
            "ranker": (raw_ranker_cos_before_flare if raw_ranker_cos_before_flare is not None else scores["cosine"])[short],
        }
        if has_fla_ch:
            ch_vals["frag_loss_ana"] = frag_loss_ana_short
        fiora_pending = s.pop("_fiora_v2_pending", None)
        fiora_v2_info: dict[str, Any] | None = None
        if raw_glacier_before_iceberg is not None:
            gl_src = raw_glacier_before_iceberg
        elif "glacier" in scores:
            gl_src = scores["glacier"]
        else:
            gl_src = None
        if gl_src is not None:
            if fiora_pending is not None:
                from pipeline.fiora_timstof import prod_scorer as fiora_prod

                blended_gl, blend_stats = fiora_prod.blend_fiora_into_glacier_slot(
                    gl_src, fiora_pending["full_fiora"], mol, short, n_mol, fiora_pending["weight"], fill_na_k=bool(fiora_pending["fill_na_k"]),
                )
                ch_vals["glacier"] = blended_gl[short]
                raw_fiora_arr = np.asarray(fiora_pending["full_fiora"][short], dtype=np.float64)
                if cv2_out is not None:
                    cv2_out["raw_fiora_v2_short"] = raw_fiora_arr
                if (_mc_cv2 := get_active_mass_vnp_cache()) is not None:
                    _mc_cv2["raw_fiora_v2_short"] = raw_fiora_arr
                fiora_v2_info = {**fiora_pending["info"], **blend_stats}
                log(
                    f"  fiora_v2: alpha={fiora_v2_info['weight']:.3f} metric={fiora_v2_info['metric']} "
                    f"max_spec={fiora_v2_info['max_spectra']} blended={blend_stats['n_blended']} "
                    f"backfilled={blend_stats['n_backfilled']} dev={fiora_v2_info['device']} ({fiora_v2_info['seconds']:.1f}s)"
                )
            else:
                ch_vals["glacier"] = gl_src[short]
        ef_pending = s.pop("_extra_forward_pending", None)
        ef_info: dict[str, Any] | None = None
        gl_pre_ef_short: np.ndarray | None = None
        ef_act_mols: np.ndarray | None = None
        if ef_pending is not None and ef_pending["target"] == "glacier_slot" and "glacier" in ch_vals:
            from pipeline.extra_forward import runner as ef_runner

            gl_pre_ef_short = np.asarray(ch_vals["glacier"], dtype=np.float64).copy()
            ch_vals["glacier"], ef_act_mols, ef_bstats = ef_runner.blend_extra_forward_into_glacier_slot(
                ch_vals["glacier"], ef_pending["scores_by_model"], ef_pending["weights_by_model"], mol[short], n_mol,
            )
            ef_info = {**ef_pending["info"], **ef_bstats}
            log(
                f"  extra_forward: name={ef_info['name']} target=glacier_slot blended={ef_bstats['n_blended']} "
                f"backfilled={ef_bstats['n_backfilled']} stdR={ef_bstats['mean_std_ratio']:.6f} "
                f"(err={ef_bstats['max_abs_std_ratio_err']:.2e}) ({ef_info['seconds']:.1f}s)"
            )
        if raw_fl_v1_short is not None:
            ch_vals["flare_v1"] = raw_fl_v1_short
        if raw_fl_v2_short is not None:
            ch_vals["flare_v2"] = raw_fl_v2_short
        if raw_ice_short is not None:
            ch_vals["iceberg"] = raw_ice_short
        if raw_subformula_ranker_short is not None:
            ch_vals["subformula_ranker"] = raw_subformula_ranker_short

        regimes = scv2.molecule_regimes_from_spectra(spec, n_mol)
        new_sp_short, cv2_stats = scv2.apply_combiner(
            combiner_v2_cfg, mol, short, n_mol, ch_vals, base_spectral_short, regimes,
            without_cosine=without_cosine,
            aprior_short=aprior_centered_short,
            aprior_weight_override=aprior_weight,
        )
        cv2_pre_fg3_sp_short = new_sp_short
        if gl_pre_ef_short is not None and (cv2_out is not None or get_active_mass_vnp_cache() is not None or bool(ef_pending.get("strict_cv2_std_lock"))):
            cv2_pre_fg3_sp_short, _ = scv2.apply_combiner(
                combiner_v2_cfg, mol, short, n_mol, {**ch_vals, "glacier": gl_pre_ef_short}, base_spectral_short, regimes,
                without_cosine=without_cosine,
                aprior_short=aprior_centered_short,
                aprior_weight_override=aprior_weight,
            )
            if bool(ef_pending.get("strict_cv2_std_lock")) and ef_act_mols is not None and ef_act_mols.any():
                sl_m = np.asarray(mol[short], dtype=np.int64)
                for mi in np.flatnonzero(ef_act_mols):
                    rm = sl_m == int(mi)
                    if int(rm.sum()) < 2:
                        continue
                    sd0, sd1 = float(np.std(cv2_pre_fg3_sp_short[rm])), float(np.std(new_sp_short[rm]))
                    if sd0 > 1e-12 and sd1 > 1e-12:
                        new_sp_short[rm] = float(np.mean(cv2_pre_fg3_sp_short[rm])) + (new_sp_short[rm] - float(np.mean(new_sp_short[rm]))) * (sd0 / sd1)
        if ef_pending is not None and ef_pending["target"] == "combiner_v2":
            from pipeline.extra_forward import runner as ef_runner

            new_sp_short, _ef_act, ef_bstats = ef_runner.blend_extra_forward_into_combiner_v2(
                new_sp_short, ef_pending["scores_by_model"], ef_pending["weights_by_model"], mol[short], n_mol,
            )
            ef_info = {**ef_pending["info"], **ef_bstats}
            log(
                f"  extra_forward: name={ef_info['name']} target=combiner_v2 blended={ef_bstats['n_blended']} "
                f"stdR={ef_bstats['mean_std_ratio']:.6f} (err={ef_bstats['max_abs_std_ratio_err']:.2e}) ({ef_info['seconds']:.1f}s)"
            )
        fg3_pending = s.pop("_fiora_g3_pending", None)
        fg3_info: dict[str, Any] | None = None
        if fg3_pending is not None:
            from pipeline.fiora_g3 import prod_scorer as fg3_prod

            new_sp_short, fg3_blend_stats = fg3_prod.blend_fiora_g3_into_combiner_v2(
                new_sp_short,
                fg3_pending["short_fg3"],
                mol[short],
                n_mol,
                weight=float(fg3_pending["weight"]),
                non_nak_mol_mask=fg3_pending["non_nak_mol_mask"],
            )
            fg3_info = {**fg3_pending["info"], **fg3_blend_stats}
            log(
                f"  fiora_g3: w={fg3_info['weight']:.3f} metric={fg3_info['metric']} "
                f"routing={fg3_info['routing']} blended={fg3_blend_stats['n_blended']} "
                f"nak_excl={fg3_blend_stats['n_skipped_nak']} stdR={fg3_blend_stats['mean_std_ratio']:.6f} "
                f"(err={fg3_blend_stats['max_abs_std_ratio_err']:.2e}) dev={fg3_info['device']} "
                f"({fg3_info['seconds']:.1f}s)"
            )
        new_total = total.copy()
        new_total[short] = prior[short] + s["formula"][short] + (0.0 if has_fla_ch else frag_loss_ana_short) + new_sp_short
        s["score"] = new_total
        if cv2_out is not None:
            cv2_out["new_sp_short"] = new_sp_short
            cv2_out["cv2_pre_w13c1_sp_short"] = cv2_pre_fg3_sp_short
        if (_mc_cv2 := get_active_mass_vnp_cache()) is not None:
            _mc_cv2["cv2_pre_w13c1_sp_short"] = np.asarray(cv2_pre_fg3_sp_short, dtype=np.float64)
        secs = round(time.time() - t_cv2, 2)
        info = {
            "path": str(combiner_v2_path.resolve()),
            "sha256": combiner_v2_sha,
            "family": combiner_v2_cfg["family"],
            "channels": list(combiner_v2_cfg["channels"]),
            "stats": cv2_stats,
            "seconds": secs,
            **({"fiora_v2": fiora_v2_info} if fiora_v2_info is not None else {}),
            **({"fiora_g3": fg3_info} if fg3_info is not None else {}),
            **({"extra_forward": ef_info} if ef_info is not None else {}),
        }
        log(
            f"  Spectral Combiner v2 ({combiner_v2_cfg['family']}, {len(combiner_v2_cfg['channels'])} channels): "
            f"combined {cv2_stats['molecules_combined']:,} mols, std {cv2_stats['mean_std_base']} -> {cv2_stats['mean_std_new']} "
            f"(shrinkage {cv2_stats['shrinkage_pct']}%) in {secs} s"
        )
        return info, secs

    if aprior_centered_short is not None and float(aprior_weight or 0.0) > 0.0:
        ap_short = short if short is not None else np.arange(len(mol), dtype=np.int64)
        new_total = s["score"].copy()
        new_total[ap_short] = new_total[ap_short] + float(aprior_weight) * aprior_centered_short
        s["score"] = new_total
    return None, None


def apply_meta_reranker(
    *,
    meta_reranker_cfg: dict,
    meta_reranker_path: Path,
    meta_reranker_sha: str,
    s: dict[str, Any],
    prior: np.ndarray,
    mol: np.ndarray,
    short: np.ndarray | None,
    n_mol: int,
    spec: dict,
    col: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    per_ckpt_cos: dict | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    rich_out: dict | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    library: np.ndarray,
    reference,
    without_cosine,
    log=print,
) -> tuple[dict[str, Any], float]:
    """Apply variance-safe, rank-calibrated Level-2 Meta-Reranker keeping prior & formula frozen."""
    from pipeline.isomer_rank import meta_reranker as MR

    t_mr = time.time()
    if short is not None and len(short) > 0:
        sl_mol = mol[short]
        mr_rnames = list(meta_reranker_cfg["ranker_names"])
        base_rk_all = raw_ranker_cos_before_flare if raw_ranker_cos_before_flare is not None else scores["cosine"]
        avail_ckpts = {k: v for k, v in (per_ckpt_cos or {}).items() if k != "__ordered__"}
        file_map = dict(meta_reranker_cfg.get("ranker_file_map") or {})
        if len(mr_rnames) == 1 and not avail_ckpts:
            rk_parts_sl = {mr_rnames[0]: np.asarray(base_rk_all[short], dtype=np.float64)}
        else:
            rk_parts_sl = {}
            used_keys: set[str] = set()
            for rn in mr_rnames:
                target_name = file_map.get(rn, rn)
                hits = [
                    k for k in avail_ckpts
                    if k == target_name or Path(k).stem == target_name or Path(k).stem == Path(target_name).stem
                ]
                if len(hits) != 1:
                    raise RuntimeError(
                        f"meta_reranker expects unique checkpoint match for {rn!r} (target {target_name!r}); "
                        f"matched {hits} from available {sorted(avail_ckpts)}"
                    )
                hit_k = hits[0]
                if hit_k in used_keys:
                    raise RuntimeError(f"meta_reranker checkpoint {hit_k!r} matched multiple ranker_names in {mr_rnames}")
                used_keys.add(hit_k)
                rk_parts_sl[rn] = np.asarray(avail_ckpts[hit_k][short], dtype=np.float64)

        gl_base = raw_glacier_before_iceberg if raw_glacier_before_iceberg is not None else scores.get("glacier")
        gl_sl = np.asarray(gl_base[short], dtype=np.float64) if gl_base is not None else None
        gl_rich_sl = None
        if bool(meta_reranker_cfg.get("include_rich_glacier", True)) and rich_out and "sel" in rich_out:
            from pipeline.isomer_rank import setrank as SR
            rich_all = np.full((len(mol), len(SR.RICH_GLACIER_COLS)), np.nan, dtype=np.float64)
            if len(rich_out["sel"]):
                rich_all[rich_out["sel"]] = rich_out["rich_sel"]
            rs = rich_all[short]
            col_i = {c: idx for idx, c in enumerate(SR.RICH_GLACIER_COLS)}
            p_pres = np.nan_to_num(rs[:, col_i["glacier_pos_present"]], nan=0.0)
            n_pres = np.nan_to_num(rs[:, col_i["glacier_neg_present"]], nan=0.0)
            tot_p = p_pres + n_pres
            has_any = tot_p > 0.0
            p_cos = np.nan_to_num(rs[:, col_i["glacier_pos_cos"]], nan=0.0)
            n_cos = np.nan_to_num(rs[:, col_i["glacier_neg_cos"]], nan=0.0)
            p_ent = np.nan_to_num(rs[:, col_i["glacier_pos_ent"]], nan=0.0)
            n_ent = np.nan_to_num(rs[:, col_i["glacier_neg_ent"]], nan=0.0)
            gl_rich_sl = {
                "glacier_cos": np.where(has_any, (p_cos * p_pres + n_cos * n_pres) / np.maximum(tot_p, 1.0), np.nan),
                "glacier_ent": np.where(has_any, (p_ent * p_pres + n_ent * n_pres) / np.maximum(tot_p, 1.0), np.nan),
                "glacier_fwd_cov": np.where(has_any, rs[:, col_i["glacier_fwd_cov"]], np.nan),
                "glacier_rev_miss": np.where(has_any, rs[:, col_i["glacier_rev_miss"]], np.nan),
            }

        qctx = MR.extract_query_context(spec, n_mol)
        X_mr, fnames_mr = MR.build_meta_features(
            mol_short=sl_mol, n_molecules=n_mol, ranker_parts=rk_parts_sl, ranker_names=mr_rnames,
            glacier_hybrid=gl_sl, glacier_rich=gl_rich_sl, flare_v1=raw_fl_v1_short, flare_v2=raw_fl_v2_short,
            frag=scores["frag"][short] if "frag" in scores else None,
            loss=scores["loss"][short] if "loss" in scores else None,
            ana=scores["ana"][short] if "ana" in scores else None,
            iceberg=raw_ice_short,
            formula_llr=col["formula_llr"][short], formula_key=col["formula_key"][short],
            regimes=qctx["regimes"], query_ctx=qctx,
            lib_sim=library[short] if (bool(meta_reranker_cfg.get("include_library", False)) and reference is not None) else None,
            include_rich_glacier=bool(meta_reranker_cfg.get("include_rich_glacier", True)),
            include_library=bool(meta_reranker_cfg.get("include_library", False)),
            rr_k=float(meta_reranker_cfg.get("rr_k", 10.0)),
        )
        base_sp_short = s["score"][short] - prior[short] - s["formula"][short]
        new_sp_short, mr_stats = MR.apply_meta_reranker(
            meta_reranker_cfg, sl_mol, n_mol, X_mr, fnames_mr, base_sp_short,
            regimes=qctx["regimes"], without_cosine=without_cosine,
        )
        new_total = s["score"].copy()
        new_total[short] = prior[short] + s["formula"][short] + new_sp_short
        s["score"] = new_total
    else:
        mr_stats = {"molecules_reranked": 0, "mean_std_base": 0.0, "mean_std_new": 0.0, "shrinkage_pct": 0.0}

    secs = round(time.time() - t_mr, 2)
    info = {
        "path": str(meta_reranker_path.resolve()),
        "sha256": meta_reranker_sha,
        "family": meta_reranker_cfg["family"],
        "n_features": int(len(meta_reranker_cfg["feature_names"])),
        "stats": mr_stats,
        "seconds": secs,
    }
    log(
        f"  Level-2 Meta-Reranker ({meta_reranker_cfg['family']}, {len(meta_reranker_cfg['feature_names'])} features): "
        f"reranked {mr_stats['molecules_reranked']:,} mols, std {mr_stats['mean_std_base']} -> {mr_stats['mean_std_new']} "
        f"(shrinkage {mr_stats['shrinkage_pct']}%) in {secs} s"
    )
    return info, secs


def apply_listnet(
    *,
    listnet_cfg: dict,
    listnet_source: str | None,
    s: dict[str, Any],
    prior: np.ndarray,
    mol: np.ndarray,
    short: np.ndarray | None,
    n_mol: int,
    spectra: Path,
    molecules: list[str],
    col: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    cos: np.ndarray | None,
    per_ckpt_cos: dict | None,
    rich_out: dict | None,
    library: np.ndarray,
    lib_exact: np.ndarray,
    reference,
    e180_info: dict | None,
    log=print,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Apply Wave 2 Two-Stage Zero-Identity Linear ListNet re-scoring."""
    from pipeline.isomer_rank import setrank as SR

    t_ln = time.time()
    ln_rnames = list(listnet_cfg["ranker_names"])
    ln_params = listnet_cfg["params"]
    ln_want_feats = list(ln_params["feature_names"])
    ln_sb = listnet_cfg.get("stage_b") or {}
    ln_dmax = float("inf") if ln_sb.get("delta_max") is None else float(ln_sb["delta_max"])
    ln_center_prior = bool(ln_sb.get("center_prior", True))
    ln_lp = listnet_cfg.get("library_promotion") or {}
    ln_promo_mode = str(ln_lp.get("mode", "hybrid_exact"))
    ln_promo_cut = float(ln_lp.get("cutoff", 0.85))
    ln_promo_tb = float(ln_lp.get("tie_band", 0.05))
    ln_metric = str(ln_lp.get("metric", "entropy"))
    ln_cross = bool(ln_lp.get("cross_adduct", True))
    ln_min_m = int(ln_lp.get("min_matched_peaks", 2))

    if short is not None and len(short) > 0:
        sl_mol = mol[short]
        ordered_parts = (per_ckpt_cos or {}).get("__ordered__")
        if ordered_parts is not None and len(ordered_parts) == len(ln_rnames):
            rcos_sl = {rn: np.nan_to_num(part[short], nan=0.0) for rn, part in zip(ln_rnames, ordered_parts)}
        elif len(ln_rnames) == 1 and cos is not None:
            rcos_sl = {ln_rnames[0]: np.nan_to_num(cos[short], nan=0.0)}
        else:
            raise RuntimeError(
                f"ListNet expects {len(ln_rnames)} ranker checkpoints ({ln_rnames}), "
                f"got {0 if ordered_parts is None else len(ordered_parts)}"
            )

        rich_all = np.zeros((len(mol), len(SR.RICH_GLACIER_COLS)), dtype=np.float64)
        if rich_out and "sel" in rich_out and len(rich_out["sel"]):
            rich_all[rich_out["sel"]] = rich_out["rich_sel"]
        rich_sl = rich_all[short]
        qctx_mols = (rich_out or {}).get("query_ctx") or SR.extract_query_context_per_molecule({}, n_mol)

        raw_frag_sl = scores["frag"][short] if "frag" in scores else np.zeros(len(short), dtype=np.float64)
        raw_loss_sl = scores["loss"][short] if "loss" in scores else np.zeros(len(short), dtype=np.float64)
        raw_ana_sl = (scores["ana"][short] if "ana" in scores else np.zeros(len(short), dtype=np.float64)) if listnet_cfg.get("include_analogue", True) else None

        if listnet_cfg.get("include_library", False):
            if reference is not None:
                lex_sl = lib_exact[short]
                lany_sl = library[short]
            else:
                lex_sl = np.zeros(len(short), dtype=np.float64)
                lany_sl = np.zeros(len(short), dtype=np.float64)
        else:
            lex_sl = lany_sl = None

        ppm_sl = None
        if listnet_cfg.get("include_ppm", False):
            ppm_all = SR.compute_calibrated_ppm_features(spectra, molecules, mol, col["formula_key"])
            ppm_sl = {k: v[short] for k, v in ppm_all.items()}

        X_sl, fnames, _ = SR.build_shortlist_features(
            mol_codes=sl_mol, ranker_cosines=rcos_sl, rich_glacier=rich_sl,
            formula_llr=col["formula_llr"][short].astype(np.float64),
            formula_key=col["formula_key"][short].astype(np.uint64),
            frag_water=raw_frag_sl.astype(np.float64), loss=raw_loss_sl.astype(np.float64),
            query_ctx=qctx_mols, ranker_names=ln_rnames,
            lib_exact_sim=lex_sl, lib_any_sim=lany_sl, analogue_sim=raw_ana_sl, ppm_features=ppm_sl,
        )
        if fnames != ln_want_feats:
            raise ValueError(f"ListNet feature schema mismatch: stage built {len(fnames)} features, model expects {len(ln_want_feats)}")
        sa = SR.score_linear_listnet(X_sl, fnames, ln_params)
        sb = SR.apply_bounded_prior(sa, prior[short], delta_max=ln_dmax, mol_codes=sl_mol, center_prior=ln_center_prior)

        pfs_base = prior + s["formula"] + (np.nan_to_num(s["spectral"], nan=0.0) if s["spectral"] is not None else 0.0)
        in_sl_mask = np.zeros(len(mol), dtype=bool)
        in_sl_mask[short] = True
        full_sc = np.full(len(mol), -1e9, dtype=np.float64)
        full_sc[short] = sb
        if (~in_sl_mask).any():
            min_by_m = np.full(n_mol, np.inf, dtype=np.float64)
            np.minimum.at(min_by_m, sl_mol, sb)
            min_by_m = np.where(np.isfinite(min_by_m), min_by_m, 0.0)
            non_i = np.flatnonzero(~in_sl_mask)
            fb_sc = 10.0 * np.tanh(np.nan_to_num(pfs_base[non_i], nan=-1e6) / 20.0)
            full_sc[non_i] = min_by_m[mol[non_i]] - 1000.0 + fb_sc
        s["score"] = full_sc

    secs = round(time.time() - t_ln, 2)
    info = {
        "source": listnet_source,
        "version": listnet_cfg.get("version"),
        "architecture": listnet_cfg.get("architecture"),
        "n_params": int(len(ln_want_feats)),
        "ranker_names": ln_rnames,
        "stage_b": {"delta_max": None if np.isinf(ln_dmax) else ln_dmax, "center_prior": ln_center_prior},
        "library_promotion": {"mode": ln_promo_mode, "cutoff": ln_promo_cut, "tie_band": ln_promo_tb},
        "e180_exclude_keys": e180_info,
        "seconds": secs,
    }
    ln_meta = {
        "dmax": ln_dmax,
        "promo_mode": ln_promo_mode,
        "promo_cut": ln_promo_cut,
        "promo_tb": ln_promo_tb,
        "metric": ln_metric,
        "cross": ln_cross,
        "min_m": ln_min_m,
    }
    log(
        f"  Wave 2 ListNet ({info['n_params']} params, delta_max={ln_dmax:g}, promo={ln_promo_mode}@{ln_promo_cut}): "
        f"scored {0 if short is None else len(short):,} shortlisted candidates in {secs} s"
    )
    return info, ln_meta, secs


def apply_batch_delta_net_post_stage(
    *,
    mol: np.ndarray,
    n_mol: int,
    molecules: list[str],
    rows: np.ndarray,
    keys,
    col: dict[str, np.ndarray],
    s_score: np.ndarray,
    order_lib: np.ndarray | None,
    order_cutoff: float | np.ndarray,
    candidates: Path,
    spectra: Path,
    smiles_loader,
    bdn_cache: dict[str, Any] | None = None,
    log=print,
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Apply Track 1C confidence-gated biosynthetic-delta batch networking (`RECOMMENDED_CONFIG`).

    Runs strictly within the current isolated query batch using `nolib_conf` anchors, never overrides
    library-promoted candidates, and matches `batch_delta_net.cube_hook_recommended` with `max_abs_diff = 0.0`.
    """
    import pandas as pd
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import batch_delta_net as BDN

    t_bdn = time.time()
    cfg = BDN.RECOMMENDED_CONFIG
    tot_in = np.asarray(s_score, dtype=np.float64)
    frank = col["formula_rank"].astype(np.int32, copy=False)
    keys_arr = keys.to_numpy(zero_copy_only=False) if hasattr(keys, "to_numpy") else np.asarray(keys, dtype=object)

    if n_mol == 0 or len(tot_in) == 0:
        info = {"version": BDN.VERSION, "n_batches": 0, "n_anchors": 0, "n_queries_updated": 0, "seconds": 0.0}
        return tot_in.copy(), info, 0.0

    # Load SMILES only for rows needed by apply_batch_delta_network (top `cfg.scope` per molecule
    # under nolib order, plus any library-promoted top row) for exact parity without reading all rows.
    perm_nl, _ = score.order(mol, np.nan_to_num(tot_in, nan=-1e9), frank, None, 0.75)
    pm_nl = mol[perm_nl]
    st_nl = np.searchsorted(pm_nl, np.arange(n_mol))
    en_nl = np.r_[st_nl[1:], len(perm_nl)]
    needed_parts = [
        perm_nl[int(st_nl[m]) : min(int(en_nl[m]), int(st_nl[m]) + cfg.scope)]
        for m in range(n_mol)
        if en_nl[m] > st_nl[m]
    ]
    if order_lib is not None:
        perm_lib, prom_lib = score.order(mol, np.nan_to_num(tot_in, nan=-1e9), frank, order_lib, order_cutoff)
        pm_l = mol[perm_lib]
        st_l = np.searchsorted(pm_l, np.arange(n_mol))
        en_l = np.r_[st_l[1:], len(perm_lib)]
        prom_rows = [
            int(perm_lib[int(st_l[m])])
            for m in range(n_mol)
            if en_l[m] > st_l[m] and prom_lib[int(perm_lib[int(st_l[m])])]
        ]
        if prom_rows:
            needed_parts.append(np.asarray(prom_rows, dtype=np.int64))

    smiles_arr = np.full(len(mol), "", dtype=object)
    if needed_parts:
        need_idx = np.unique(np.concatenate(needed_parts))
        src = rows[need_idx]
        o = np.argsort(src, kind="stable")
        smiles_arr[need_idx[o]] = smiles_loader(candidates / "candidates.parquet", src[o])

    cache = bdn_cache if bdn_cache is not None else {}
    if "spectra_list" not in cache:
        sp_df = pd.read_parquet(
            spectra,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "precursor_mz"],
        )
        sp_map = A.molecule_spectra(sp_df)
        cache["spectra_list"] = [sp_map.get(str(m), []) for m in molecules]
    spectra_list = cache["spectra_list"]

    precomputed = None
    if n_mol >= 2:
        if "batch_pairs" not in cache:
            cache["batch_pairs"] = {
                "__all__": BDN.compute_batch_pairs(
                    spectra_list,
                    sim_mode=cfg.sim_mode,
                    min_matched=cfg.min_matched,
                    window_da=cfg.window_da,
                )
            }
        precomputed = cache["batch_pairs"]

    tot_new, stats = BDN.apply_batch_delta_network(
        mol_arr=mol,
        n_mol=n_mol,
        mol_ids=molecules,
        tot=tot_in,
        frank=frank,
        keys=keys_arr,
        smiles=smiles_arr,
        formula_key=col["formula_key"],
        spectra=spectra_list,
        lib_sim=order_lib,
        lib_cut=order_cutoff,
        batch_ids=None,
        config=cfg,
        precomputed_batch_pairs=precomputed,
    )
    secs = round(time.time() - t_bdn, 2)
    info = {
        "version": BDN.VERSION,
        "w_tan": cfg.w_tan,
        "w_struct": cfg.w_struct,
        "sim_mode": cfg.sim_mode,
        "min_sim": cfg.min_sim,
        "anchor_mode": cfg.anchor_mode,
        "anchor_min_p1": cfg.anchor_min_p1,
        "anchor_min_margin": cfg.anchor_min_margin,
        "query_max_p1": cfg.query_max_p1,
        "enable_uniq": cfg.enable_uniq,
        **stats,
        "seconds": secs,
    }
    log(
        f"  Track 1C batch_delta_net (w_tan={cfg.w_tan:g}, {cfg.sim_mode}>={cfg.min_sim:g}, {cfg.anchor_mode}): "
        f"{stats['n_anchors']} anchors, {stats['n_queries_updated']} queries updated, "
        f"{stats['n_bio_delta_edges']} bio-delta edges in {secs} s"
    )
    return tot_new, info, secs


def order_and_cut(
    *,
    cfg: combiner.Configuration,
    mol: np.ndarray,
    n_mol: int,
    s_score: np.ndarray,
    formula_rank: np.ndarray,
    library: np.ndarray,
    lib_exact: np.ndarray,
    reference,
    library_mode: str,
    library_tie_band: float,
    cutoff: float,
    keep: int,
    short: np.ndarray | None,
    first,
    e180_mask: np.ndarray | None,
    eff_e180_policy: str,
    e180_high_gate_cutoff: float,
    listnet_cfg: dict | None,
    ln_meta: dict | None,
    spec: dict | None = None,
    library_light_cutoff: float | None = None,
    library_light_precursor_mz: float = library_match.DEFAULT_LIGHT_PRECURSOR_MZ,
    order_cutoff_override: float | np.ndarray | None = None,
    library_promotion_guard: str | None = None,
    promotion_guard_info: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Order candidates per molecule with library promotion / tie-breaking and cut to `keep`."""
    t1 = time.time()
    if listnet_cfg is not None and ln_meta is not None:
        from pipeline.isomer_rank import setrank as SR
        if reference is None or ln_meta["promo_mode"] == "continuous":
            perm, promoted = score.order(mol, s_score, formula_rank, None, cutoff, first=first)
        else:
            perm, promoted = SR.order_with_library_mode(
                mol, s_score, formula_rank, lib_exact, library,
                mode=ln_meta["promo_mode"], cutoff=ln_meta["promo_cut"], tie_band=ln_meta["promo_tb"],
            )
    else:
        order_lib = None if library_mode == "continuous" else library
        tie_band = 0.0 if library_mode == "legacy" else float(library_tie_band)
        use_e180_hg = eff_e180_policy == "high_gate" and e180_mask is not None
        if order_cutoff_override is not None and order_lib is not None:
            order_cutoff = order_cutoff_override
        elif order_lib is not None and (library_light_cutoff is not None or use_e180_hg):
            order_cutoff = library_match.effective_library_cutoff(
                float(cutoff),
                mol,
                spec if spec is not None else {},
                e180_mask=(e180_mask if use_e180_hg else None),
                e180_high_gate_cutoff=float(e180_high_gate_cutoff),
                light_cutoff=library_light_cutoff,
                light_precursor_mz=float(library_light_precursor_mz),
            )
        else:
            order_cutoff = cutoff
        eff_guard = None if library_mode != "fragment_max" else library_promotion_guard
        perm, promoted = combiner.order(
            cfg, mol, s_score, formula_rank, order_lib, order_cutoff,
            short=short, first=first, library_tie_band=tie_band,
            library_promotion_guard=eff_guard, telemetry_out=promotion_guard_info,
        )
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    rank = np.arange(len(perm)) - starts[pm] + 1
    kept = perm[rank <= keep]
    kept_rank = rank[rank <= keep]
    return kept, kept_rank, promoted, round(time.time() - t1, 1)


def order_description(
    *,
    library_mode: str,
    library_tie_band: float,
    listnet_info: dict | None,
    ln_meta: dict | None,
    library_promotion_guard: str | None = None,
) -> str:
    """Human-readable ordering rule recorded in `record['config']['order']`."""
    if listnet_info is not None and ln_meta is not None:
        return (
            f"Wave 2 ListNet ({ln_meta['promo_mode']}@{ln_meta['promo_cut']}, tie_band={ln_meta['promo_tb']}); "
            f"Stage B delta_max={ln_meta['dmax']:g}; ties: formula_rank, then candidates' contract order"
        )
    if library_mode == "legacy":
        return combiner.ORDER_RULE
    if library_mode == "continuous":
        return "score descending (continuous library bonus added to score, no hard cutoff promotion); ties: formula_rank, then candidates' contract order"
    desc = combiner.ORDER_RULE + (
        f"; promoted matches within band {float(library_tie_band)} of molecule's best tie-broken by score descending"
        if float(library_tie_band) > 0.0
        else ""
    )
    if library_promotion_guard not in (None, "none"):
        desc += f"; promotion guard {library_promotion_guard} (finite bonus 2.0+25*(lib-cut) below 0.95, hard-locked >=0.95)"
    return desc


def write_outputs(
    *,
    out: Path,
    candidates: Path,
    molecules: list[str],
    mols,
    mol: np.ndarray,
    rows: np.ndarray,
    keys,
    col: dict[str, np.ndarray],
    s: dict[str, Any],
    term: np.ndarray,
    library: np.ndarray,
    lib_spectra: np.ndarray,
    promoted: np.ndarray,
    kept: np.ndarray,
    kept_rank: np.ndarray,
    spec: dict,
    smiles_loader,
    write_files: bool = True,
) -> tuple[pa.Table, pa.Table, np.ndarray, float]:
    """Write `ranked.parquet` and `molecules.parquet` under `out`."""
    t1 = time.time()
    n_mol = len(molecules)
    src = rows[kept]
    o = np.argsort(src, kind="stable")
    smiles = np.empty(len(src), object)
    smiles[o] = smiles_loader(candidates / "candidates.parquet", src[o])
    names = np.array(molecules, object)
    ranked = pa.table(
        {
            "molecule_id": pa.array(names[mol[kept]].tolist(), pa.string()),
            "rank": pa.array(kept_rank.astype(np.int32)),
            "key": keys.take(pa.array(kept)),
            "smiles": pa.array(smiles.tolist(), pa.string()),
            "formula_key": pa.array(col["formula_key"][kept], pa.uint64()),
            "formula_rank": pa.array(col["formula_rank"][kept].astype(np.int32)),
            "score": pa.array(s["score"][kept]),
            "prior": pa.array(s["prior"][kept]),
            "formula": pa.array(s["formula"][kept]),
            "spectral": pa.nulls(len(kept), pa.float64()) if s["spectral"] is None else pa.array(s["spectral"][kept], pa.float64(), from_pandas=True),
            "fragment": pa.nulls(len(kept), pa.float64()) if s["fragment"] is None else pa.array(s["fragment"][kept], pa.float64()),
            "analogue": pa.nulls(len(kept), pa.float64()) if s["analogue"] is None else pa.array(s["analogue"][kept], pa.float64()),
            "library_cosine": pa.array(library[kept], pa.float64(), from_pandas=True),
            "library_spectra": pa.array(lib_spectra[kept].astype(np.int32)),
            "promoted": pa.array(promoted[kept]),
            "source": pa.array([SOURCE] * len(kept), pa.string()),
            "simulated": pa.array(term[kept], pa.float64(), from_pandas=True),
        },
        schema=RANKED_SCHEMA,
    )
    if ranked.column("smiles").null_count:
        raise RuntimeError("a kept candidate has no SMILES")
    if write_files:
        pq.write_table(ranked, out / "ranked.parquet", compression="zstd")
    write_ranked_s = round(time.time() - t1, 1)

    n_cand = np.bincount(mol, minlength=n_mol)
    n_ref = np.bincount(mol, weights=np.isfinite(library), minlength=n_mol).astype(np.int64)
    n_prom = np.bincount(mol, weights=promoted, minlength=n_mol).astype(np.int64)
    n_spec = np.bincount(spec["mol"], minlength=n_mol)
    pos = {m: i for i, m in enumerate(molecules)}
    out_rows = []
    for r in mols.itertuples(index=False):
        i = pos[r.molecule_id]
        ranked_ = n_cand[i] > 0
        out_rows.append({
            "molecule_id": r.molecule_id,
            "isomer_status": r.status,
            "status": "ranked" if ranked_ else "fallback",
            "n_spectra": int(n_spec[i]),
            "n_candidates": int(n_cand[i]),
            "n_with_reference": int(n_ref[i]),
            "n_promoted": int(n_prom[i]),
            "n_guesses": int(min(n_cand[i], MAX_GUESSES)) if ranked_ else 1,
        })
    mt = pa.Table.from_pylist(out_rows, schema=MOLECULE_SCHEMA)
    if write_files:
        pq.write_table(mt, out / "molecules.parquet", compression="zstd")
    return ranked, mt, n_prom, write_ranked_s


def validate_glacier_routing(opts: dict[str, Any]) -> dict[str, Any]:
    """Validate routed GLACIER options upfront and return derived routing flags."""
    from pipeline.isomer_rank import simulated as _sim_cfg

    pos_ckpt, pos_sims = opts["glacier_pos_checkpoint"], opts["glacier_pos_simulations"]
    pos_inst, pos_mode = opts["glacier_pos_instrument"], opts["glacier_pos_mode"]
    neg_ckpt, neg_sims = opts["glacier_neg_checkpoint"], opts["glacier_neg_simulations"]
    neg_inst, neg_cache, neg_mode = opts["glacier_neg_instrument"], opts["glacier_neg_cache"], opts["glacier_neg_mode"]
    neg_null, e_match = opts["glacier_neg_null_energy"], opts["glacier_energy_match"]
    null_e, merge_m = opts["glacier_null_energy"], opts["glacier_merge_mode"]
    metric, scope, ew = opts["glacier_metric"], opts["glacier_metric_scope"], opts["glacier_entropy_weight"]
    bs, ion_loss = opts["glacier_batch_size"], opts["glacier_ion_loss_mode"]

    if metric not in _sim_cfg.METRICS:
        raise ValueError(f"glacier_metric {metric!r}: one of {_sim_cfg.METRICS}")
    if scope not in _sim_cfg.METRIC_SCOPES:
        raise ValueError(f"glacier_metric_scope {scope!r}: one of {_sim_cfg.METRIC_SCOPES}")
    if null_e not in _sim_cfg.NULL_ENERGY_POLICIES:
        raise ValueError(f"glacier_null_energy {null_e!r}: one of {_sim_cfg.NULL_ENERGY_POLICIES}")
    if merge_m not in _sim_cfg.MERGE_MODES:
        raise ValueError(f"glacier_merge_mode {merge_m!r}: one of {_sim_cfg.MERGE_MODES}")
    if isinstance(ew, bool) or not np.isfinite(float(ew)) or not (0.0 <= float(ew) <= 1.0):
        raise ValueError(f"glacier_entropy_weight {ew!r}: must be a finite value in [0, 1]")
    if pos_ckpt is not None and not Path(pos_ckpt).is_file():
        raise FileNotFoundError(f"{pos_ckpt}: positive GLACIER checkpoint file does not exist")
    if pos_inst not in ("timsTOF", "Orbitrap", "QTOF"):
        raise ValueError(f"glacier_pos_instrument {pos_inst!r}: one of ('timsTOF', 'Orbitrap', 'QTOF')")
    if pos_sims is not None and len(pos_sims) == 0 and pos_ckpt is None:
        raise ValueError("glacier_pos_simulations must not be empty when glacier_pos_checkpoint is not provided")
    has_pos_sims = bool(pos_sims)
    if pos_inst != "timsTOF" and pos_ckpt is None and not has_pos_sims:
        raise ValueError(f"glacier_pos_instrument={pos_inst!r} requires glacier_pos_checkpoint or glacier_pos_simulations")
    if pos_mode not in _sim_cfg.POS_MODES:
        raise ValueError(f"glacier_pos_mode {pos_mode!r}: one of {_sim_cfg.POS_MODES}")
    if neg_mode not in _sim_cfg.NEG_MODES:
        raise ValueError(f"glacier_neg_mode {neg_mode!r}: one of {_sim_cfg.NEG_MODES}")
    eff_neg_null = "35ev" if neg_null is None else neg_null
    if eff_neg_null not in _sim_cfg.NEG_NULL_ENERGY_POLICIES:
        raise ValueError(f"glacier_neg_null_energy {neg_null!r}: one of {_sim_cfg.NEG_NULL_ENERGY_POLICIES}")
    if neg_inst not in _sim_cfg.NEG_INSTRUMENTS:
        raise ValueError(f"glacier_neg_instrument {neg_inst!r}: one of {_sim_cfg.NEG_INSTRUMENTS}")
    if neg_ckpt is not None and not Path(neg_ckpt).is_file():
        raise FileNotFoundError(f"{neg_ckpt}: negative GLACIER checkpoint file does not exist")
    if neg_sims is not None and len(neg_sims) == 0 and neg_ckpt is None:
        raise ValueError("glacier_neg_simulations must not be empty when glacier_neg_checkpoint is not provided")
    has_neg_sims = bool(neg_sims)
    use_native_neg = neg_ckpt is not None or has_neg_sims or neg_cache is not None
    if not use_native_neg and (neg_mode != "mh35" or neg_inst != "timsTOF" or eff_neg_null != "35ev"):
        raise ValueError(
            f"glacier_neg_mode={neg_mode!r} / glacier_neg_instrument={neg_inst!r} / "
            f"glacier_neg_null_energy={eff_neg_null!r} require glacier_neg_checkpoint or glacier_neg_simulations"
        )
    if eff_neg_null != "35ev" and neg_mode != "adduct_energy":
        raise ValueError(f"glacier_neg_null_energy={eff_neg_null!r} requires glacier_neg_mode='adduct_energy'")
    if neg_cache is not None and neg_ckpt is None and not has_neg_sims:
        raise ValueError("glacier_neg_cache requires glacier_neg_checkpoint or glacier_neg_simulations")
    if not bool(e_match) and null_e != "35ev":
        if not (use_native_neg and neg_mode == "adduct_energy" and eff_neg_null in ("inherit", "match")):
            raise ValueError(f"glacier_null_energy={null_e!r} requires glacier_energy_match=True")
    if ion_loss not in _sim_cfg.ION_LOSS_MODES:
        raise ValueError(f"glacier_ion_loss_mode {ion_loss!r}: one of {_sim_cfg.ION_LOSS_MODES}")
    if bs is not None:
        if isinstance(bs, (bool, np.bool_)) or not isinstance(bs, (int, np.integer)) or int(bs) < 1:
            raise ValueError(f"glacier_batch_size {bs!r}: integer >= 1")
        bs = int(bs)
    uses_energy_plan = bool(e_match) or (pos_mode == "adduct_energy") or (use_native_neg and neg_mode == "adduct_energy")
    if not uses_energy_plan and merge_m != "bpi":
        raise ValueError(
            f"glacier_merge_mode={merge_m!r} requires glacier_energy_match=True, glacier_pos_mode='adduct_energy', or glacier_neg_mode='adduct_energy'"
        )
    return {
        "has_pos_sims": has_pos_sims,
        "has_neg_sims": has_neg_sims,
        "use_native_neg": use_native_neg,
        "eff_neg_null_energy": eff_neg_null,
        "glacier_batch_size": bs,
    }


def build_record(
    *,
    contract: str,
    version: str,
    outputs: tuple[str, ...],
    cfg: combiner.Configuration,
    opts: dict[str, Any],
    q: float,
    annotated_first: bool,
    cutoff: float,
    keep: int,
    reference,
    candidates: Path,
    c_record: dict,
    spectra: Path,
    spectra_sha256: str,
    chain_sha256: str | None,
    weights_file: Path | None,
    cosines,
    ranker,
    w_info: dict,
    sim_info: dict | None,
    spectral_info: dict | None,
    frag_info: dict | None,
    ana_info: dict | None,
    np_info: dict | None,
    share_info: dict | None,
    flag_info: dict | None,
    emb_info: dict | None,
    batch_info: dict | None,
    listnet_info: dict | None,
    ln_meta: dict | None,
    e180_info: dict | None,
    flare_info: dict | None,
    iceberg_info: dict | None,
    combiner_v2_info: dict | None,
    meta_reranker_info: dict | None,
    aprior_info: dict | None,
    lib_info: dict | None,
    hide_info: dict | None,
    ranked: pa.Table,
    mt: pa.Table,
    with_candidates: list[str],
    mol: np.ndarray,
    duplicates: int,
    ann: np.ndarray,
    spec: dict,
    library: np.ndarray,
    promoted: np.ndarray,
    n_prom: np.ndarray,
    timing: dict,
    t0: float,
    batch_delta_net_info: dict[str, Any] | None = None,
    virtual_np_info: dict[str, Any] | None = None,
    deep_reach_info: dict[str, Any] | None = None,
    promotion_guard_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the `isomer_rank` stage `record.json` payload."""
    status = mt.column("status").to_pylist()
    isomer_status = mt.column("isomer_status").to_pylist()
    eff_promo_guard = library_match.validate_library_promotion_guard(
        opts.get("library_promotion_guard"), library_mode=opts["library_mode"],
    )
    return {
        "stage": "isomer_rank",
        "contract": contract,
        "version": version,
        "config": {
            "weights_set": cfg.name,
            "q": q,
            "annotated_first": bool(annotated_first),
            "class_order": score.ANNOTATED_FIRST_RULE if annotated_first else "none: the class term at q is part of the score",
            "cutoff": cutoff,
            "keep": keep,
            "max_guesses": MAX_GUESSES,
            "class": score.CLASS_RULE,
            "annotation_flags": list(score.ANNOTATION_FLAGS),
            "in_library_read": False,
            "pop": score.POP_RULE,
            "configuration": cfg.describe(),
            "score": (
                "prior + "
                + " + ".join(f"{c} ({' + '.join(f'{combiner.WEIGHT[k]} * {k}' for k in m if k in cfg.scorers)})" for c, m in combiner.COLUMNS if set(m) & set(cfg.scorers))
                + (" + continuous_library_bonus" if (reference is not None and opts["library_mode"] == "continuous" and listnet_info is None) else "")
            ),
            "fragment": frag_info,
            "analogue": ana_info,
            **({"natural_product_likeness": np_info} if np_info is not None else {}),
            **({"natural_product_likeness_share": share_info} if share_info is not None else {}),
            **({"natural_product_flags": flag_info} if flag_info is not None else {}),
            **({"embedding_analogue": emb_info} if emb_info is not None else {}),
            **({"batch": batch_info} if batch_info is not None else {}),
            **({"listnet": listnet_info} if listnet_info is not None else {}),
            **({"e180_exclude_keys": e180_info} if e180_info is not None else {}),
            **({"flare": flare_info} if flare_info is not None else {}),
            **({"iceberg": iceberg_info} if iceberg_info is not None else {}),
            **({"spectral_combiner_v2": combiner_v2_info} if combiner_v2_info is not None else {}),
            **({"meta_reranker": meta_reranker_info} if meta_reranker_info is not None else {}),
            **({"batch_delta_net": batch_delta_net_info} if batch_delta_net_info is not None else {}),
            **({"aprior": aprior_info} if aprior_info is not None else {}),
            "order": order_description(
                library_mode=opts["library_mode"], library_tie_band=opts["library_tie_band"],
                listnet_info=listnet_info, ln_meta=ln_meta,
                library_promotion_guard=eff_promo_guard,
            ),
            "weights": w_info,
            "simulated": sim_info,
            "spectral": None if "cosine" not in cfg.scorers else {
                "model": spectral_info["model"],
                "combine": (
                    "the adduct-weighted mean over the molecule's query spectra with peaks (all when none has one) of the cosine "
                    "between the spectrum's embedding and the candidate's (rounded through float16); a row without one takes its molecule's lowest; "
                    "a molecule without any (no spectrum with a finite embedding) is scored by the no-cosine rule, with the formula-only set's "
                    "a and lambda and a null spectral term (molecules_without_a_cosine); spectra without a usable precursor are not read"
                ),
                "no_cosine_weights": {k: combiner.resolve(combiner.FORMULA_ONLY)[k] for k in ("a", "lambda")},
                "adduct_weights": cfg.ranker.get("adduct_weights") or "legacy",
                "adduct_weights_table": cfg.ranker.get("adduct_weights_table"),
                **{k: v for k, v in spectral_info.items() if k not in ("seconds",)},
            },
            "library": library_match.library_record_block(
                reference=reference, library_mode=opts["library_mode"], library_metric=opts["library_metric"],
                library_cross_adduct=opts["library_cross_adduct"], library_min_matched=opts["library_min_matched"],
                library_cutoff=opts["library_cutoff"], library_light_cutoff=opts["library_light_cutoff"],
                library_light_precursor_mz=opts["library_light_precursor_mz"],
                library_polarity_blend=opts["library_polarity_blend"],
                library_min_linear_cosine=opts["library_min_linear_cosine"],
                library_tie_band=opts["library_tie_band"],
                library_promotion_guard=eff_promo_guard,
                library_promotion_guard_info=promotion_guard_info,
                lib_weight=opts["lib_weight"], lib_floor=opts["lib_floor"],
                multi_adduct_bonus=opts["multi_adduct_bonus"], listnet_info=listnet_info, ln_meta=ln_meta,
            ),
            "statuses": STATUSES,
        },
        "input": {
            "candidates": str(candidates),
            "candidates_git_commit": c_record.get("git_commit"),
            "candidates_top": c_record["config"].get("top"),
            "index": c_record.get("index"),
            "spectra": str(spectra),
            "spectra_sha256": spectra_sha256,
            "spectra_checked_against_the_chain": chain_sha256 is not None,
            "reference": None if lib_info is None else lib_info["reference"],
            "hide": hide_info if hide_info is not None else "none: every reference spectrum is visible",
            "weights_file": weights_file and str(weights_file),
            "cosines": cosines and ([str(c) for c in cosines] if isinstance(cosines, (list, tuple)) else str(cosines)),
            "simulations": None if sim_info is None else {
                "stores": sim_info["stores"], "cache": sim_info["cache"], "glacier": sim_info["glacier"],
                **({
                    "pos_checkpoint": sim_info["pos_checkpoint"], "pos_stores": sim_info["pos_stores"], "pos_cache": sim_info["pos_cache"],
                    "pos_mode": sim_info.get("pos_mode", "mh"), "neg_checkpoint": sim_info["neg_checkpoint"], "neg_stores": sim_info["neg_stores"],
                    "neg_cache": sim_info["neg_cache"], "neg_mode": sim_info["neg_mode"], "neg_instrument": sim_info["neg_instrument"],
                    "neg_null_energy": sim_info.get("neg_null_energy", "35ev"),
                } if sim_info.get("routed") else {}),
            },
            "ranker": None if "cosine" not in cfg.scorers else {
                "path": None if cosines is not None else (
                    [str(scorers.resolve_ranker_checkpoint(f, scorers.checkpoint_folder(ranker))) for f in cfg.ranker["ranker_files"]] if cfg.ranker.get("ranker_files") else str(getattr(ranker, "path", ranker))
                ),
                "sha256": spectral_info["ranker_sha256"],
            },
            **({"flare": {"path": flare_info.get("checkpoint") or flare_info.get("path"), "sha256": flare_info.get("checkpoint_sha256") or flare_info.get("sha256"), "mode": flare_info["mode"]}} if flare_info is not None else {}),
            **({"iceberg": {"path": iceberg_info.get("checkpoint") or iceberg_info.get("path"), "sha256": iceberg_info.get("checkpoint_sha256") or iceberg_info.get("sha256"), "mode": iceberg_info["mode"]}} if iceberg_info is not None else {}),
            **({"spectral_combiner_v2": {"path": combiner_v2_info["path"], "sha256": combiner_v2_info["sha256"], "family": combiner_v2_info["family"]}} if combiner_v2_info is not None else {}),
            **({"meta_reranker": {"path": meta_reranker_info["path"], "sha256": meta_reranker_info["sha256"], "family": meta_reranker_info["family"]}} if meta_reranker_info is not None else {}),
            **({"aprior": {"path": aprior_info.get("model_path"), "sha256": aprior_info.get("model_sha256"), "weight": aprior_info.get("weight")}} if aprior_info is not None else {}),
        },
        "counts": {
            "molecules": len(mt),
            "molecules_by_status": {k: status.count(k) for k in STATUSES},
            "molecules_by_isomer_status": {k: isomer_status.count(k) for k in sorted(set(isomer_status))},
            "molecules_with_candidates": len(with_candidates),
            "candidates": int(len(mol)),
            "duplicate_keys_dropped": int(duplicates),
            "candidates_annotated": int(ann.sum()),
            "spectra": spec["counts"],
            "query_spectra_used": int(len(spec["mol"])),
            "library": None if lib_info is None else lib_info["counts"],
            "candidates_with_reference": int(np.isfinite(library).sum()),
            "candidates_promoted": int(promoted.sum()),
            "molecules_with_a_promoted_candidate": int((n_prom > 0).sum()),
            "rows_written": int(ranked.num_rows),
            "guesses_per_molecule": quantiles(mt.column("n_guesses").to_numpy()),
            "candidates_per_molecule": quantiles(mt.column("n_candidates").to_numpy()),
        },
        "timing_s": {**timing, "library_detail": None if lib_info is None else lib_info["timing_s"], "total": round(time.time() - t0, 1)},
        **({"virtual_np": virtual_np_info} if virtual_np_info is not None else {}),
        **({"deep_reach": deep_reach_info} if deep_reach_info is not None else {}),
        "git_commit": git_commit(),
        "outputs": list(outputs),
    }


def normalize_primary_hide(hide) -> tuple[bool, Path | str | None]:
    """Validate and normalize primary `stage.run(..., hide=...)`.

    Returns `(disable_primary_library, normalized_hide)`:
      - `hide is False` (or `np.bool_(False)`) -> `(True, None)` (primary output runs nolib while
        `reference` stays available for `extra_hides` entries and `analogue`).
      - `hide is True` (or `np.bool_(True)`) -> raises `ValueError`.
      - `hide is None` -> `(False, None)`.
      - `str | Path` -> validates non-empty string and returns `(False, hide)`.
    """
    if hide is None:
        return False, None
    if isinstance(hide, (bool, np.bool_)):
        if bool(hide):
            raise ValueError("hide=True is invalid; pass None, False (nolib), or a hide file path")
        return True, None
    if isinstance(hide, (str, Path)):
        if not str(hide).strip():
            raise ValueError("hide path must not be empty or whitespace")
        return False, hide
    raise ValueError(f"hide must be None, False, or a file path (got {type(hide).__name__})")


def validate_extra_hides(
    extra_hides: dict[str, tuple[str | Path | bool | None, str | Path]] | None,
    *,
    primary_out: Path,
    reference,
) -> list[tuple[str, Path | bool | None, Path]]:
    """Validate optional `stage.run(..., extra_hides=...)` specs upfront before acquiring locks or running scorers.

    Each entry `label -> (hide_spec, target_out)` supports:
      - `hide_spec is False`: nolib (`reference=None, hide=None`)
      - `hide_spec is None`: full `reference` with `hide=None`
      - `hide_spec` is `str | Path`: `reference` with `hide=hide_spec`
    """
    if extra_hides is None:
        return []
    if not isinstance(extra_hides, dict):
        raise ValueError("extra_hides must be a dict mapping label -> (hide_spec, target_out)")
    seen_outs = {Path(primary_out).resolve()}
    parsed: list[tuple[str, Path | bool | None, Path]] = []
    for label, entry in extra_hides.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"extra_hides label {label!r}: expected non-empty string")
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"extra_hides[{label!r}]: expected (hide_spec, target_out) 2-tuple")
        hide_spec, target_out = entry
        if isinstance(hide_spec, (bool, np.bool_)):
            if bool(hide_spec):
                raise ValueError(f"extra_hides[{label!r}]: hide_spec=True is invalid (use False for nolib, None for unhidden, or a hide file path)")
            norm_hide: Path | bool | None = False
        elif hide_spec is None:
            norm_hide = None
        elif isinstance(hide_spec, (str, Path)):
            if not str(hide_spec).strip():
                raise ValueError(f"extra_hides[{label!r}]: hide_spec path must not be empty or whitespace")
            hp = Path(hide_spec)
            if not hp.is_file():
                raise FileNotFoundError(f"extra_hides[{label!r}]: hide file {hp} does not exist")
            norm_hide = hp
        else:
            raise ValueError(f"extra_hides[{label!r}]: hide_spec must be False, None, or a file path (got {type(hide_spec).__name__})")
        if norm_hide is not False and reference is None:
            raise ValueError(f"extra_hides[{label!r}]: hide_spec={norm_hide!r} requires reference != None")
        if not isinstance(target_out, (str, Path)):
            raise ValueError(f"extra_hides[{label!r}]: target_out must be a path (got {type(target_out).__name__})")
        if not str(target_out).strip():
            raise ValueError(f"extra_hides[{label!r}]: target_out must not be empty or whitespace")
        out_p = Path(target_out)
        out_res = out_p.resolve()
        if out_res in seen_outs:
            raise ValueError(f"extra_hides[{label!r}]: target_out {out_p} duplicates another output directory")
        seen_outs.add(out_res)
        parsed.append((label, norm_hide, out_p))
    return parsed


def finalize_and_write_mode(
    *,
    target_out: Path,
    mode_reference,
    mode_hide,
    base_score: np.ndarray,
    s: dict[str, Any],
    term: np.ndarray,
    contract: str,
    version: str,
    outputs: tuple[str, ...],
    cfg: combiner.Configuration,
    opts: dict[str, Any],
    fctx: dict[str, Any],
    eff_e180_policy: str,
    q: float,
    annotated_first: bool,
    cutoff: float,
    keep: int,
    candidates: Path,
    c_record: dict,
    spectra: Path,
    spectra_sha256: str,
    chain_sha256: str | None,
    weights_file: Path | None,
    cosines,
    ranker,
    molecules: list[str],
    mols,
    mol: np.ndarray,
    rows: np.ndarray,
    keys,
    col: dict[str, np.ndarray],
    n_mol: int,
    short: np.ndarray | None,
    first,
    spec: dict,
    scores: dict[str, np.ndarray],
    cos: np.ndarray | None,
    per_ckpt_cos: dict | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    rich_out: dict | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    without_cosine,
    prior: np.ndarray,
    w_info: dict,
    sim_info: dict | None,
    spectral_info: dict | None,
    frag_info: dict | None,
    ana_info: dict | None,
    np_info: dict | None,
    share_info: dict | None,
    flag_info: dict | None,
    emb_info: dict | None,
    batch_info: dict | None,
    flare_info: dict | None,
    iceberg_info: dict | None,
    combiner_v2_info: dict | None,
    aprior_info: dict | None,
    with_candidates: list[str],
    duplicates: int,
    ann: np.ndarray,
    base_timing: dict,
    t0: float,
    smiles_loader,
    plain_fn,
    kw_for_fn,
    glacier=None,
    cv2_new_sp_short: np.ndarray | None = None,
    cv2_pre_w13c1_sp_short: np.ndarray | None = None,
    raw_fiora_v2_short: np.ndarray | None = None,
    eff_neg_null_energy: str = "35ev",
    threads: int | None = None,
    processes: int | None = None,
    virtual_np_index=None,
    virtual_scorer_fn=None,
    bdn_cache: dict[str, Any] | None = None,
    model_cache: dict[str, Any] | None = None,
    extlib_ref=None,
    extlib_load_info: dict[str, Any] | None = None,
    log=print,
) -> dict[str, Any]:
    """Run library matching, optional library-aware rerankers, ordering, and output writing for one library mode."""
    target_out = Path(target_out)
    target_out.mkdir(parents=True, exist_ok=True)
    for old in outputs:
        (target_out / old).unlink(missing_ok=True)

    mode_s = {**s, "score": base_score}
    mode_timing = dict(base_timing)
    meta_reranker_cfg = fctx["meta_reranker_cfg"]
    listnet_cfg = fctx["listnet_cfg"]

    lib_res = library_match.apply_library_matching(
        reference=mode_reference, mol=mol, keys=keys, molecules=molecules, spec=spec, hide=mode_hide,
        total_score=mode_s["score"], eff_e180_policy=eff_e180_policy, listnet_cfg=listnet_cfg, log=log,
        **kw_for_fn(library_match.apply_library_matching, opts),
    )
    library, lib_exact, lib_spectra = lib_res["library"], lib_res["lib_exact"], lib_res["lib_spectra"]
    lib_info, hide_info, e180_info, e180_mask = lib_res["lib_info"], lib_res["hide_info"], lib_res["e180_info"], lib_res["e180_mask"]
    mode_s["score"] = lib_res["score"]
    if lib_res["seconds"] is not None:
        mode_timing["library"] = lib_res["seconds"]

    # Optional T27 0-isomer external library gap-fill overlay:
    # Fires ONLY on molecules with zero primary-library promotion at strict high-gate >= extlib_gapfill_cutoff.
    extlib_gapfill_info: dict[str, Any] | None = None
    extlib_order_cutoff: np.ndarray | None = None
    if mode_reference is not None and extlib_ref is not None and opts["library_mode"] == "fragment_max":
        from pipeline.isomer_rank.cosine import BELOW_PRECURSOR

        t_ext = time.time()
        use_e180_hg_ext = eff_e180_policy == "high_gate" and e180_mask is not None
        if opts["library_light_cutoff"] is not None or use_e180_hg_ext:
            eff_cut_prim = library_match.effective_library_cutoff(
                float(cutoff),
                mol,
                spec,
                e180_mask=(e180_mask if use_e180_hg_ext else None),
                e180_high_gate_cutoff=float(opts["e180_high_gate_cutoff"]),
                light_cutoff=opts["library_light_cutoff"],
                light_precursor_mz=float(opts["library_light_precursor_mz"]),
            )
        else:
            eff_cut_prim = np.full(len(mol), float(cutoff), dtype=np.float64)
        prim_prom = np.isfinite(library) & (library >= eff_cut_prim)
        mol_has_prim = np.bincount(mol, weights=prim_prom.astype(np.int64), minlength=n_mol) > 0
        ext_cut = float(opts.get("extlib_gapfill_cutoff", 0.82))
        ext_mm = int(opts.get("extlib_gapfill_min_matched", 4))
        ext_kidx = extlib_ref.key_index(keys)
        ext_kidx = np.where(mol_has_prim[mol], -1, ext_kidx)
        n_ext_cands = int((ext_kidx >= 0).sum())
        n_ext_prom_cands = 0
        n_ext_prom_mols = 0
        if n_ext_cands > 0:
            lib_ext, lib_ext_spec, _, _ = library_match.library_matches(
                extlib_ref,
                mol,
                ext_kidx,
                spec,
                None,
                log=lambda *a: None,
                metric=opts["library_metric"],
                cross_adduct=bool(opts["library_cross_adduct"]),
                below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=ext_mm,
                adduct_floor=float(opts["lib_floor"]),
                polarity_blend=float(opts["library_polarity_blend"]),
                min_linear_cosine=float(opts["library_min_linear_cosine"]),
            )
            ext_pass = np.isfinite(lib_ext) & (lib_ext >= ext_cut) & (~mol_has_prim[mol])
            if ext_pass.any():
                library = np.asarray(library, dtype=np.float64).copy()
                lib_spectra = np.asarray(lib_spectra, dtype=np.int32).copy()
                extlib_order_cutoff = eff_cut_prim.copy()
                library[ext_pass] = np.fmax(np.nan_to_num(library[ext_pass], nan=-np.inf), lib_ext[ext_pass])
                lib_spectra[ext_pass] = np.maximum(lib_spectra[ext_pass], lib_ext_spec[ext_pass])
                extlib_order_cutoff[ext_pass] = np.minimum(extlib_order_cutoff[ext_pass], ext_cut)
                n_ext_prom_cands = int(ext_pass.sum())
                n_ext_prom_mols = int(len(np.unique(mol[ext_pass])))
        ext_secs = round(time.time() - t_ext, 3)
        mode_timing["extlib_gapfill"] = ext_secs
        extlib_gapfill_info = {
            **(dict(extlib_load_info) if extlib_load_info is not None else {}),
            "cutoff": ext_cut,
            "min_matched": ext_mm,
            "candidates_queried": n_ext_cands,
            "candidates_promoted": n_ext_prom_cands,
            "molecules_promoted": n_ext_prom_mols,
            "match_seconds": ext_secs,
        }
        log(
            f"  extlib_gapfill (cutoff>={ext_cut:.2f}, min_matched>={ext_mm}): "
            f"queried {n_ext_cands:,} unpromoted cands, promoted {n_ext_prom_cands:,} cands "
            f"across {n_ext_prom_mols:,} mols ({ext_secs} s)"
        )

    # Optional F7-AnaCross relative-spectrum comparator (default OFF): variance-locked blend into the shortlisted
    # spectral scores, after library matching and the gap-fill, before the batch networking post-stage and ordering.
    anacross_info: dict[str, Any] | None = None
    if opts.get("anacross_checkpoints") and float(opts.get("anacross_weight") or 0.0) > 0.0 and mode_reference is not None:
        from pipeline.orth_anacross.prod_scorer import apply_mode_anacross

        mode_s["score"], anacross_info, mode_timing["anacross"] = apply_mode_anacross(
            opts=opts, mode_reference=mode_reference, mode_hide=mode_hide, score=mode_s["score"], prior=prior, mol=mol,
            rows=rows, keys=keys, col=col, short=short, molecules=molecules, n_mol=n_mol, candidates=candidates,
            spectra=spectra, smiles_loader=smiles_loader, cache=bdn_cache, threads=threads, processes=processes, log=log,
        )

    # Optional W18B DreaMS-Ana v2 retrieval + Count-Morgan + ΔFormula + LogSumExp (default OFF): variance-locked blend.
    dreams_ana_info: dict[str, Any] | None = None
    if opts.get("dreams_ana_config") and float(opts.get("dreams_ana_weight") or 0.0) > 0.0 and mode_reference is not None:
        from pipeline.dreams_ana.prod_scorer import apply_mode_dreams_ana

        mode_s["score"], dreams_ana_info, mode_timing["dreams_ana"] = apply_mode_dreams_ana(
            opts=opts, mode_reference=mode_reference, mode_hide=mode_hide, score=mode_s["score"], prior=prior, mol=mol,
            rows=rows, keys=keys, col=col, short=short, molecules=molecules, n_mol=n_mol, candidates=candidates,
            spectra=spectra, smiles_loader=smiles_loader, cache=bdn_cache, log=log,
        )

    # Optional W18B IDF-ModCos-Ana diagnostic-peak analogue reranker (default OFF): variance-locked blend.
    # Non-_keep1 modes preserve exact pre-BDN order; `_keep1` runs strictly post-BDN so Rank-1 lock cannot be
    # overturned by downstream BDN confidence gates.
    idf_modcos_info: dict[str, Any] | None = None
    _idf_enabled = bool(
        opts.get("idf_modcos_tables") and float(opts.get("idf_modcos_weight") or 0.0) > 0.0 and mode_reference is not None
    )
    _idf_keep1_post_bdn = str(opts.get("idf_modcos_mode") or "armC_sqrt_mz").endswith("_keep1")
    if _idf_enabled and not _idf_keep1_post_bdn:
        from pipeline.isomer_rank.idf_modcos_ana import apply_mode_idf_modcos_ana

        mode_s["score"], idf_modcos_info, mode_timing["idf_modcos_ana"] = apply_mode_idf_modcos_ana(
            opts=opts, mode_reference=mode_reference, mode_hide=mode_hide, score=mode_s["score"], prior=prior, mol=mol,
            rows=rows, keys=keys, col=col, short=short, molecules=molecules, candidates=candidates,
            spectra=spectra, smiles_loader=smiles_loader, cache=bdn_cache, threads=threads, processes=processes, log=log,
        )

    meta_reranker_info = listnet_info = ln_meta = None
    if meta_reranker_cfg is not None:
        meta_reranker_info, mode_timing["meta_reranker"] = apply_meta_reranker(
            meta_reranker_cfg=meta_reranker_cfg, meta_reranker_path=fctx["meta_reranker_path"], meta_reranker_sha=fctx["meta_reranker_sha"],
            s=mode_s, prior=prior, mol=mol, short=short, n_mol=n_mol, spec=spec, col=col, scores=scores,
            per_ckpt_cos=per_ckpt_cos, raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
            raw_glacier_before_iceberg=raw_glacier_before_iceberg, rich_out=rich_out,
            raw_fl_v1_short=raw_fl_v1_short, raw_fl_v2_short=raw_fl_v2_short, raw_ice_short=raw_ice_short,
            library=library, reference=mode_reference, without_cosine=without_cosine, log=log,
        )
    if listnet_cfg is not None:
        listnet_info, ln_meta, mode_timing["listnet"] = apply_listnet(
            listnet_cfg=listnet_cfg, listnet_source=fctx["listnet_source"], s=mode_s, prior=prior, mol=mol, short=short,
            n_mol=n_mol, spectra=spectra, molecules=molecules, col=col, scores=scores, cos=cos, per_ckpt_cos=per_ckpt_cos,
            rich_out=rich_out, library=library, lib_exact=lib_exact, reference=mode_reference, e180_info=e180_info, log=log,
        )

    batch_delta_net_info = None
    if bool(opts.get("batch_delta_net")):
        order_lib_bdn = None if (mode_reference is None or opts["library_mode"] == "continuous") else library
        use_e180_hg_bdn = eff_e180_policy == "high_gate" and e180_mask is not None
        if extlib_order_cutoff is not None and order_lib_bdn is not None:
            order_cut_bdn: float | np.ndarray = extlib_order_cutoff
        elif order_lib_bdn is not None and (opts["library_light_cutoff"] is not None or use_e180_hg_bdn):
            order_cut_bdn = library_match.effective_library_cutoff(
                float(cutoff),
                mol,
                spec,
                e180_mask=(e180_mask if use_e180_hg_bdn else None),
                e180_high_gate_cutoff=float(opts["e180_high_gate_cutoff"]),
                light_cutoff=opts["library_light_cutoff"],
                light_precursor_mz=float(opts["library_light_precursor_mz"]),
            )
        else:
            order_cut_bdn = cutoff
        mode_s["score"], batch_delta_net_info, mode_timing["batch_delta_net"] = apply_batch_delta_net_post_stage(
            mol=mol, n_mol=n_mol, molecules=molecules, rows=rows, keys=keys, col=col,
            s_score=mode_s["score"], order_lib=order_lib_bdn, order_cutoff=order_cut_bdn,
            candidates=candidates, spectra=spectra, smiles_loader=smiles_loader,
            bdn_cache=bdn_cache, log=log,
        )

    if _idf_enabled and _idf_keep1_post_bdn:
        from pipeline.isomer_rank.idf_modcos_ana import apply_mode_idf_modcos_ana

        mode_s["score"], idf_modcos_info, mode_timing["idf_modcos_ana"] = apply_mode_idf_modcos_ana(
            opts=opts, mode_reference=mode_reference, mode_hide=mode_hide, score=mode_s["score"], prior=prior, mol=mol,
            rows=rows, keys=keys, col=col, short=short, molecules=molecules, candidates=candidates,
            spectra=spectra, smiles_loader=smiles_loader, cache=bdn_cache, threads=threads, processes=processes, log=log,
        )

    eff_promo_guard = library_match.validate_library_promotion_guard(
        opts.get("library_promotion_guard"), library_mode=opts["library_mode"],
    )
    promotion_guard_info: dict[str, Any] | None = {} if eff_promo_guard is not None else None
    kept, kept_rank, promoted, mode_timing["order"] = order_and_cut(
        cfg=cfg, mol=mol, n_mol=n_mol, s_score=mode_s["score"], formula_rank=col["formula_rank"],
        library=library, lib_exact=lib_exact, reference=mode_reference, library_mode=opts["library_mode"],
        library_tie_band=opts["library_tie_band"], cutoff=cutoff, keep=keep, short=short, first=first,
        e180_mask=e180_mask, eff_e180_policy=eff_e180_policy, e180_high_gate_cutoff=opts["e180_high_gate_cutoff"],
        listnet_cfg=listnet_cfg, ln_meta=ln_meta,
        spec=spec, library_light_cutoff=opts["library_light_cutoff"],
        library_light_precursor_mz=opts["library_light_precursor_mz"],
        order_cutoff_override=extlib_order_cutoff,
        library_promotion_guard=eff_promo_guard,
        promotion_guard_info=promotion_guard_info,
    )
    use_virtual_np = int(opts.get("virtual_np_kmax") or 0) > 0
    use_deep_reach = bool(opts.get("deep_reach", False))
    use_mass_vnp = opts.get("mass_vnp_dir") is not None
    if use_virtual_np and use_deep_reach:
        raise ValueError("deep_reach=True and virtual_np_kmax > 0 are mutually exclusive")
    defer_write = use_virtual_np or use_deep_reach or use_mass_vnp
    ranked, mt, n_prom, mode_timing["write_ranked"] = write_outputs(
        out=target_out, candidates=candidates, molecules=molecules, mols=mols, mol=mol, rows=rows, keys=keys, col=col,
        s=mode_s, term=term, library=library, lib_spectra=lib_spectra, promoted=promoted, kept=kept, kept_rank=kept_rank,
        spec=spec, smiles_loader=smiles_loader, write_files=not defer_write,
    )
    virtual_np_info = None
    deep_reach_info = None
    mass_vnp_info = None
    if use_virtual_np:
        from pipeline.isomer_rank import virtual_np_stage

        ranked, mt, virtual_np_info = virtual_np_stage.apply_virtual_np_post_stage(
            ranked=ranked,
            mt=mt,
            molecules=molecules,
            mol=mol,
            keys=keys,
            col=col,
            kept=kept,
            s=mode_s,
            term=term,
            short=short,
            spec=spec,
            spectra_path=spectra,
            c_record=c_record,
            cfg=cfg,
            opts=opts,
            reference=mode_reference,
            mode_hide=mode_hide,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=fctx["combiner_v2_cfg"],
            cv2_new_sp_short=cv2_new_sp_short,
            per_ckpt_cos=per_ckpt_cos,
            raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
            raw_glacier_before_iceberg=raw_glacier_before_iceberg,
            raw_fl_v1_short=raw_fl_v1_short,
            raw_fl_v2_short=raw_fl_v2_short,
            raw_ice_short=raw_ice_short,
            eff_neg_null_energy=eff_neg_null_energy,
            keep=keep,
            threads=threads,
            processes=processes,
            index_path=virtual_np_index,
            virtual_scorer_fn=virtual_scorer_fn,
            log=log,
        )
        mode_timing["virtual_np"] = virtual_np_info["seconds"]
    elif use_deep_reach:
        from pipeline.isomer_rank import deep_reach_stage

        c3_capture: dict[str, Any] | None = {} if opts.get("c3_placer_config") else None
        ranked_pre_reach = ranked if c3_capture is not None else None
        ranked, mt, deep_reach_info = deep_reach_stage.apply_deep_reach_post_stage(
            ranked=ranked,
            mt=mt,
            molecules=molecules,
            mol=mol,
            keys=keys,
            col=col,
            kept=kept,
            s=mode_s,
            term=term,
            short=short,
            spec=spec,
            spectra_path=spectra,
            c_record=c_record,
            cfg=cfg,
            opts=opts,
            reference=mode_reference,
            mode_hide=mode_hide,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=fctx["combiner_v2_cfg"],
            cv2_new_sp_short=cv2_new_sp_short,
            per_ckpt_cos=per_ckpt_cos,
            raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
            raw_glacier_before_iceberg=raw_glacier_before_iceberg,
            raw_fl_v1_short=raw_fl_v1_short,
            raw_fl_v2_short=raw_fl_v2_short,
            raw_ice_short=raw_ice_short,
            eff_neg_null_energy=eff_neg_null_energy,
            keep=keep,
            threads=threads,
            processes=processes,
            index_path=virtual_np_index,
            virtual_scorer_fn=virtual_scorer_fn,
            ann=ann,
            capture=c3_capture,
            log=log,
        )
        if c3_capture is not None:  # W16 Big 1C live Class 3 placer on the deep-reach list (default OFF)
            from pipeline.c3_placer.live_stage import apply_c3_placer_post_stage

            ranked, mt, c3_placer_info = apply_c3_placer_post_stage(
                ranked_pre=ranked_pre_reach, ranked=ranked, mt=mt, capture=c3_capture, molecules=molecules, mol=mol,
                keys=keys, col=col, s=mode_s, short=short, library=library, formula_llr=scores.get("formula"),
                raw={"glacier": raw_glacier_before_iceberg, "flare_v1": raw_fl_v1_short, "flare_v2": raw_fl_v2_short,
                     "iceberg": raw_ice_short, "ranker": raw_ranker_cos_before_flare},
                spectra_path=spectra, candidates_dir=candidates, opts=opts, mode_reference=mode_reference,
                mode_hide=mode_hide, keep=keep, anacross_cache=(bdn_cache if bdn_cache is not None else {}).setdefault("orth_anacross", {}),
                scorer_kw={"cfg": cfg, "opts": opts, "ranker": ranker, "glacier": glacier, "combiner_v2_cfg":
                           fctx["combiner_v2_cfg"], "eff_neg_null_energy": eff_neg_null_energy, "threads": threads,
                           "processes": max(1, int(processes or 1)), "virtual_scorer_fn": virtual_scorer_fn},
                processes=processes, log=log, out_dir=target_out)
            deep_reach_info = {**deep_reach_info, "c3_placer": c3_placer_info}
            mode_timing["c3_placer"] = c3_placer_info["seconds"]
        mode_timing["deep_reach"] = deep_reach_info["seconds"]
    if use_mass_vnp:
        from pipeline.isomer_rank import mass_vnp

        eff_mc = model_cache if model_cache is not None else fctx.get("_mass_vnp_cache")
        if eff_mc is None:
            eff_mc = get_active_mass_vnp_cache()
        eff_cv2_pre = (
            cv2_pre_w13c1_sp_short
            if cv2_pre_w13c1_sp_short is not None
            else (eff_mc.get("cv2_pre_w13c1_sp_short") if eff_mc is not None else None)
        )
        eff_raw_fiora = (
            raw_fiora_v2_short
            if raw_fiora_v2_short is not None
            else (eff_mc.get("raw_fiora_v2_short") if eff_mc is not None else None)
        )
        try:
            ranked, mt, mass_vnp_info = mass_vnp.apply_mass_vnp_post_stage(
                ranked=ranked,
                mt=mt,
                molecules=molecules,
                mol=mol,
                keys=keys,
                col=col,
                short=short,
                library=library,
                spec=spec,
                spectra_path=spectra,
                cfg=cfg,
                opts=opts,
                mode_reference=mode_reference,
                mode_hide=mode_hide,
                ranker=ranker,
                combiner_v2_cfg=fctx["combiner_v2_cfg"],
                cv2_new_sp_short=(eff_cv2_pre if eff_cv2_pre is not None else cv2_new_sp_short),
                per_ckpt_cos=per_ckpt_cos,
                raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
                raw_glacier_before_iceberg=raw_glacier_before_iceberg,
                raw_fiora_v2_short=eff_raw_fiora,
                raw_fl_v1_short=raw_fl_v1_short,
                raw_fl_v2_short=raw_fl_v2_short,
                raw_ice_short=raw_ice_short,
                eff_neg_null_energy=eff_neg_null_energy,
                keep=keep,
                threads=threads,
                processes=processes,
                bdn_cache=bdn_cache,
                model_cache=eff_mc,
                log=log,
            )
            mode_timing["mass_vnp"] = mass_vnp_info["seconds"]
        finally:
            cleanup_mass_vnp_after_mode(eff_mc)
    else:
        set_active_mass_vnp_cache(None)
    if defer_write:
        t_wr = time.time()
        pq.write_table(ranked, target_out / "ranked.parquet", compression="zstd")
        pq.write_table(mt, target_out / "molecules.parquet", compression="zstd")
        mode_timing["write_ranked"] = round(mode_timing["write_ranked"] + (time.time() - t_wr), 1)
    record = build_record(
        contract=contract, version=version, outputs=outputs, cfg=cfg, opts=opts, q=q, annotated_first=annotated_first,
        cutoff=cutoff, keep=keep, reference=mode_reference, candidates=candidates, c_record=c_record, spectra=spectra,
        spectra_sha256=spectra_sha256, chain_sha256=chain_sha256, weights_file=weights_file, cosines=cosines, ranker=ranker,
        w_info=w_info, sim_info=sim_info, spectral_info=spectral_info, frag_info=frag_info, ana_info=ana_info,
        np_info=np_info, share_info=share_info, flag_info=flag_info, emb_info=emb_info, batch_info=batch_info,
        listnet_info=listnet_info, ln_meta=ln_meta, e180_info=e180_info, flare_info=flare_info, iceberg_info=iceberg_info,
        combiner_v2_info=combiner_v2_info, meta_reranker_info=meta_reranker_info, aprior_info=aprior_info,
        lib_info=lib_info, hide_info=hide_info, ranked=ranked, mt=mt, with_candidates=with_candidates, mol=mol,
        duplicates=duplicates, ann=ann, spec=spec, library=library, promoted=promoted, n_prom=n_prom,
        timing=mode_timing, t0=t0, batch_delta_net_info=batch_delta_net_info, virtual_np_info=virtual_np_info,
        deep_reach_info=deep_reach_info,
        promotion_guard_info=(promotion_guard_info if promotion_guard_info else None),
    )
    if extlib_gapfill_info is not None:
        record["input"]["extlib_gapfill"] = extlib_gapfill_info
    if anacross_info is not None:
        record["input"]["anacross"] = anacross_info
    if dreams_ana_info is not None:
        record["input"]["dreams_ana"] = dreams_ana_info
    if idf_modcos_info is not None:
        record["input"]["idf_modcos_ana"] = idf_modcos_info
    if mass_vnp_info is not None:
        record["input"]["mass_vnp"] = mass_vnp_info
    (target_out / "record.json").write_text(json.dumps(record, indent=1, default=plain_fn) + "\n")
    c = record["counts"]
    log(
        f"wrote {target_out}: {c['rows_written']:,} rows for {c['molecules']:,} molecules ({c['molecules_by_status']}); "
        f"{c['candidates_with_reference']:,} candidates with a library cosine, {c['candidates_promoted']:,} promoted in "
        f"{c['molecules_with_a_promoted_candidate']:,} molecules; {record['timing_s']['total']} s"
    )
    return record


def _load_top_k_seeds(ranked_dir_or_file: str | Path, top_k: int) -> tuple[set[str], dict[str, tuple[tuple[int, str, str], ...]]]:
    p = Path(ranked_dir_or_file)
    if p.is_dir():
        ranked_p = p / "ranked.parquet"
        mols_p = p / "molecules.parquet"
    else:
        ranked_p = p
        mols_p = p.parent / "molecules.parquet"
    if not ranked_p.is_file():
        raise FileNotFoundError(f"{ranked_p}: ranked.parquet does not exist")

    all_mols: set[str] = set()
    if mols_p.is_file():
        all_mols.update(str(m) for m in pq.read_table(mols_p, columns=["molecule_id"]).column("molecule_id").to_pylist())

    tbl = pq.read_table(ranked_p, columns=["molecule_id", "rank", "key", "smiles"])
    mids = tbl.column("molecule_id").to_pylist()
    ranks = tbl.column("rank").to_numpy(zero_copy_only=False)
    keys = tbl.column("key").to_pylist()
    smis = tbl.column("smiles").to_pylist()

    all_mols.update(str(m) for m in mids)
    by_mol: dict[str, list[tuple[int, str, str]]] = {}
    for mid, r, k, s in zip(mids, ranks.tolist(), keys, smis):
        ri = int(r)
        if ri <= 0:
            raise ValueError(f"{ranked_p}: invalid non-positive rank {ri} for molecule {mid!r}")
        if ri <= top_k:
            by_mol.setdefault(str(mid), []).append((ri, str(k), str(s)))

    seeds: dict[str, tuple[tuple[int, str, str], ...]] = {}
    for mid in all_mols:
        items = by_mol.get(mid)
        if not items:
            seeds[mid] = ()
        else:
            items.sort(key=lambda x: (x[0], x[1], x[2]))
            seeds[mid] = tuple(items[:top_k])
    return all_mols, seeds


def changed_seed_molecules(
    ranked_dir_a: str | Path,
    ranked_dir_b: str | Path,
    top_k: int = 5,
) -> tuple[list[str], list[str]]:
    """Compare each molecule's ordered Top-`K` `(rank, key, smiles)` seeds between two `isomer_rank` outputs.

    Accepts either stage output directories (reading `ranked.parquet` plus `molecules.parquet` for
    0-candidate fallback molecules) or direct `ranked.parquet` paths.

    Returns `(unchanged_mols, changed_mols)` as sorted lists whose disjoint union is every molecule
    present in either output. Reordering, rank changes, substitution, SMILES changes, or molecules
    present in only one output classify a molecule as changed; differences beyond rank `K` are ignored.
    """
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValueError(f"top_k {top_k!r}: integer >= 1 required")
    k = int(top_k)
    mols_a, seeds_a = _load_top_k_seeds(ranked_dir_a, k)
    mols_b, seeds_b = _load_top_k_seeds(ranked_dir_b, k)
    unchanged: list[str] = []
    changed: list[str] = []
    for mid in sorted(mols_a | mols_b):
        if mid in mols_a and mid in mols_b and seeds_a[mid] == seeds_b[mid]:
            unchanged.append(mid)
        else:
            changed.append(mid)
    return unchanged, changed
