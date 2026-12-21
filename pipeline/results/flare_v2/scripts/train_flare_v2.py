"""Wave C2 (`FLARE v2`) Upgraded Bidirectional Peak-to-Atom MaxSim Trainer.

Upgrades over FLARE v1 (`pipeline/flare/train.py`):
  1. Upgraded warm-starts (`weights_only=True`, verified exact tensor load counts):
     - Spectrum encoder (`FlareSpectrumEncoder`): defaults to Wave C1 winner `ranker_v2_v2_B_best.pt`
       (`69/69` tensors verified; supports `--ranker-init` override to `ranker_v2_v2_A_best_ema.pt`).
     - Molecule encoder (`FlareMoleculeEncoder` Graphormer): defaults to Wave A `s3_arm3_v2.pt`
       (`69/69` tensors verified; explicit `--glacier-init` override to `s3_arm3.pt`, never silent fallback!).
  2. True multi-polarity + ALL 10 competition adducts with balanced real-library adduct sampling
     (`--library-adduct-weights balanced_target`) + multi-polarity simulated sampling
     (`pos_mh:50,neg_mh:35,neg_formate:15`) + zero adduct-label dropout (`--condition-dropout 0.0`,
     `--energy-dropout 0.50`), plus 10-adduct per-epoch training & validation observability!
  3. Exact-formula constitutional isomer hard negatives (`exact_formula_negatives_clean.parquet`,
     zero-leakage verified against BOTH `banned` AND `val_keys`, pre-canonicalized GLACIER-safe)
     + exact-formula held-out validation panel (`val_exact_formula_panel.parquet`, deterministic
     multi-spectrum adduct-weighted pooling, zero per-epoch RNG variance, zero index-0 tie bias).
  4. `ModelEMA` (`decay=0.999`) with EXACT `0 ULP` frozen-tensor protection (`not requires_grad`
     or buffer or non-floating-point copied verbatim — NEVER EMA-decays frozen `fourier_enc.b` /
     `fourier_ext.b`!), per-epoch `val_ema`, and atomic `torch.save(tmp)` + `os.replace` for
     `best_ema.pt`, `best.pt`, `ema.pt`, `last.pt`.
  5. Clean AdamW parameter groups (`weight_decay=0.0` on biases, LayerNorm/ScaleNorm, Embeddings,
     and scorer scalars; differential LRs for DreaMS, FourierExtension, Graphormer, and MaxSim heads;
     cosine schedule with head warmup + backbone warmup + curriculum restart).
  6. BF16 autocast forward + strict FP32 losses/similarity/temperature/validation (`tf32` disabled
     during validation!), step-0 baseline validation (`best.pt`/`best_ema.pt` guaranteed `>= step 0`!),
     full `--resume` state restoration (model, optimizer, EMA, RNGs, step/epoch/best trackers),
     and `--max-wall-seconds` clean exit with post-loop atomic checkpoint save.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[4] if len(_THIS.parents) >= 5 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None, Path("/content/work")):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from clean.adducts import ADDUCTS  # noqa: E402
from pipeline.flare._dreams import ScaleNorm  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    ExactFormulaGraphSampler,
    LIBRARY_COLUMNS,
    MoleculeSampler,
    ParallelGraphFeaturizer,
    SpectrumStore,
    SubsetSampler,
    assert_zero_leakage,
    build_row_sampling_cdfs,
    featurize_smiles_parallel,
    filter_simulable_parallel,
    interleave,
    key_hash,
    move_spec_batch,
    parse_adduct_weights,
    pin_spec_batch,
    read_key_file,
    resolve_simulated_manifest,
)
from pipeline.flare.graph_data import (  # noqa: E402
    collate_compact_graphs,
    move_graph_batch,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB  # noqa: E402

SIMULATED_SEED_OFFSET = 7919
DEFAULT_RANKER_INIT = "/home/dean/mass-spec/build/isomer_rank/ranker/ranker_v2_v2_B_best.pt"
DEFAULT_GLACIER_INIT = "/home/dean/mass-spec/build/glacier/s3_arm3_v2.pt"

TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
RARE_ADDUCTS: frozenset[str] = frozenset(TARGET_10_ADDUCTS) - {"[M+H]+"}
LIBRARY_ADDUCT_PRESETS: dict[str, dict[str, float]] = {
    "balanced_target": {
        "[M+H]+": 1.0,
        "[M-H]-": 2.0,
        "[M+CH2O2-H]-": 3.0,
        "[M+Na]+": 5.0,
        "[M+K]+": 6.0,
        "[M+NH4]+": 4.0,
        "[M-H2O+H]+": 6.0,
        "[M-2H2O+H]+": 6.0,
        "[M+Cl]-": 5.0,
        "[M-H2O-H]-": 8.0,
        "__other__": 0.1,
    },
    "equal_adduct": {a: 1.0 for a in ADDUCT_VOCAB},
}
_NO_DECAY_MODULE_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.Embedding,
    ScaleNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _adduct_polarity(adduct: str) -> str:
    info = ADDUCTS.get(adduct)
    if info is None:
        return "unknown"
    return "positive" if int(info[0]) > 0 else "negative"


def parse_library_adduct_weights(spec: str) -> dict[int, float] | None:
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec in LIBRARY_ADDUCT_PRESETS:
        raw_map = dict(LIBRARY_ADDUCT_PRESETS[spec])
        other_w = float(raw_map.pop("__other__", 1.0))
        return {i: float(raw_map.get(ad, other_w)) for i, ad in enumerate(ADDUCT_VOCAB)}
    parsed: dict[str, float] = {}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        key, sep, val = item.rpartition(":")
        if not sep or not key.strip():
            raise ValueError(f"cannot parse library_adduct_weights {item!r}")
        w = float(val.strip())
        if w < 0.0 or not math.isfinite(w):
            raise ValueError(f"invalid weight {w} for {key!r}")
        parsed[key.strip()] = w
    other_w = parsed.pop("__other__", 1.0)
    unknown = [k for k in parsed if k not in ADDUCT_VOCAB]
    if unknown:
        raise ValueError(f"unknown adduct(s) in library_adduct_weights: {unknown}")
    out = {i: float(parsed.get(ad, other_w)) for i, ad in enumerate(ADDUCT_VOCAB)}
    if sum(out.values()) <= 0.0:
        raise ValueError(f"library_adduct_weights {spec!r} must have positive sum")
    return out


# ---------------------------------------------------------------------------------------------------
# ModelEMA with exact 0 ULP frozen-tensor protection
# ---------------------------------------------------------------------------------------------------

def _clean_state_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


class ModelEMA:
    """Exponential Moving Average for `FlareMaxSimModel` with EXACT 0 ULP frozen-tensor protection."""

    def __init__(self, model: FlareMaxSimModel, decay: float = 0.999):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must lie strictly in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._buffer_keys: set[str] = {_clean_state_key(k) for k, _ in model.named_buffers()}
        self.shadow: dict[str, torch.Tensor] = {
            _clean_state_key(k): v.detach().clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: FlareMaxSimModel) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        # remove_duplicate=False handles aliased parameters like FourierFeatures.(b, 'Fourier frequencies') cleanly!
        req_grad = {_clean_state_key(k): bool(p.requires_grad) for k, p in model.named_parameters(remove_duplicate=False)}
        s_float: list[torch.Tensor] = []
        v_float: list[torch.Tensor] = []
        for raw_k, v in model.state_dict().items():
            k = _clean_state_key(raw_k)
            s = self.shadow[k]
            vd = v.detach()
            if k in self._buffer_keys or not vd.is_floating_point() or not req_grad.get(k, False):
                # EXACT 0 ULP copy verbatim: NEVER EMA-decay frozen fourier_enc.b / fourier_ext.b or buffers!
                s.copy_(vd.to(device=s.device, dtype=s.dtype))
            elif vd.device == s.device and vd.dtype == s.dtype:
                s_float.append(s)
                v_float.append(vd)
            else:
                s.mul_(d).add_(vd.to(device=s.device, dtype=s.dtype), alpha=1.0 - d)
        if s_float:
            torch._foreach_mul_(s_float, d)
            torch._foreach_add_(s_float, v_float, alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: FlareMaxSimModel):
        """Temporarily swap EMA shadow weights into `model` in-place (preserving Parameter ids & torch.compile)."""
        sd = model.state_dict()
        backup = {k: v.detach().cpu().clone() for k, v in sd.items()}
        try:
            with torch.no_grad():
                for raw_k, v in sd.items():
                    k = _clean_state_key(raw_k)
                    v.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))
            yield model
        finally:
            with torch.no_grad():
                for raw_k, v in sd.items():
                    v.copy_(backup[raw_k].to(device=v.device, dtype=v.dtype))

    def save(
        self,
        path: str | Path,
        model: FlareMaxSimModel,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Atomically save EMA weights in exact `flare_maxsim_v1` schema (`weights_only=True, strict=True`)."""
        p = Path(path)
        sd = {k: v.detach().cpu() for k, v in self.shadow.items()}
        ext = {**(extra or {}), "ema_decay": self.decay, "ema_updates": self.num_updates, "val_is_raw_model": False}
        if model.spec_encoder.fourier_ext is not None:
            fx_b = sd.get("spec_encoder.fourier_ext.b", model.spec_encoder.fourier_ext.b)
            fourier_periods = [float(1.0 / b) for b in fx_b[0].tolist()]
        else:
            fourier_periods = []
        payload = {
            "checkpoint_kind": "flare_maxsim_v1",
            "d_int": model.spec_encoder.d_int,
            "dreams_args": model.dreams_args,
            "graphormer_args": model.graphormer_args,
            "condition_mode": model.spec_encoder.condition_mode,
            "use_instrument_token": model.spec_encoder.tokens.use_instrument,
            "fourier_periods": fourier_periods,
            "max_gamma": model.scorer.max_gamma,
            "min_scale": math.exp(model.scorer.min_log_scale),
            "max_scale": math.exp(model.scorer.max_log_scale),
            "mixed_precision": model.mixed_precision,
            "intensity_transform": (config or {}).get("intensity_transform", "linear"),
            "config": config or {},
            "extra": ext,
            "state_dict": sd,
        }
        _atomic_torch_save(payload, p)


# ---------------------------------------------------------------------------------------------------
# Clean AdamW parameter grouping (wd=0 on biases, norms, embeddings, scalars)
# ---------------------------------------------------------------------------------------------------

def _is_no_decay_param(mod: nn.Module, param_name: str, param: nn.Parameter) -> bool:
    if isinstance(mod, _NO_DECAY_MODULE_TYPES):
        return True
    if param_name in ("bias", "biases", "b", "Fourier frequencies", "alpha_logit", "gamma_logit", "log_scale", "scale"):
        return True
    if param_name.endswith(".bias") or param_name.endswith(".biases"):
        return True
    return param.ndim <= 1


def _split_module_decay(root: nn.Module, seen: set[int]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, mod in root.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            pid = id(p)
            if pid in seen or not p.requires_grad:
                continue
            seen.add(pid)
            if _is_no_decay_param(mod, pname, p):
                no_decay.append(p)
            else:
                decay.append(p)
    return decay, no_decay


def build_parameter_groups(model: FlareMaxSimModel, cfg: "TrainConfig") -> list[dict[str, Any]]:
    """Build clean AdamW parameter groups with zero weight decay on biases/norms/embeddings/scalars
    and differential LRs for pretrained DreaMS, FourierExtension, Graphormer, and MaxSim heads."""
    # Ensure intended trainable parameters have requires_grad=True (keeping frozen fourier frequencies False!)
    model.spec_encoder.set_backbone_trainable(True)
    model.mol_encoder.set_backbone_trainable(True)

    seen: set[int] = set()
    groups: list[dict[str, Any]] = []

    def _add(name: str, params: list[nn.Parameter], lr: float, wd: float) -> None:
        if params:
            groups.append({"name": name, "params": params, "lr": float(lr), "weight_decay": float(wd)})

    # 1. Pretrained DreaMS backbone + ConditionTokens (already well-trained on 10 adducts in Wave C1!)
    dr_d, dr_nd = _split_module_decay(model.spec_encoder.backbone, seen)
    tok_d, tok_nd = _split_module_decay(model.spec_encoder.tokens, seen)
    _add("dreams_decay", dr_d + tok_d, cfg.lr_dreams, cfg.weight_decay)
    _add("dreams_no_decay", dr_nd + tok_nd, cfg.lr_dreams, 0.0)

    # 2. Pretrained FourierExtension (bounded LR)
    if model.spec_encoder.fourier_ext is not None:
        fx_d, fx_nd = _split_module_decay(model.spec_encoder.fourier_ext, seen)
        _add("fourier_ext_decay", fx_d, cfg.lr_fourier_ext, cfg.weight_decay)
        _add("fourier_ext_no_decay", fx_nd, cfg.lr_fourier_ext, 0.0)

    # 3. Pretrained Graphormer molecule encoder
    gr_d, gr_nd = _split_module_decay(model.mol_encoder.graphormer, seen)
    _add("graphormer_decay", gr_d, cfg.lr_graphormer, cfg.weight_decay)
    _add("graphormer_no_decay", gr_nd, cfg.lr_graphormer, 0.0)

    # 4. New projection / gate / MaxSim scorer heads
    hd_d: list[nn.Parameter] = []
    hd_nd: list[nn.Parameter] = []
    for mod in (
        model.spec_encoder.peak_proj,
        model.spec_encoder.global_proj,
        model.spec_encoder.peak_gate,
        model.mol_encoder.atom_proj,
        model.mol_encoder.global_proj,
        model.scorer,
    ):
        d_p, nd_p = _split_module_decay(mod, seen)
        hd_d.extend(d_p)
        hd_nd.extend(nd_p)
    _add("heads_decay", hd_d, cfg.lr_heads, cfg.weight_decay)
    _add("heads_no_decay", hd_nd, cfg.lr_heads, 0.0)

    all_ids = [id(p) for g in groups for p in g["params"]]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("build_parameter_groups invariant violated: duplicate parameter across groups")
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    missing = trainable_ids - set(all_ids)
    if missing:
        raise RuntimeError(f"build_parameter_groups invariant violated: {len(missing)} trainable params missing")
    return groups


# ---------------------------------------------------------------------------------------------------
# Config & Data Loader (10-adduct balanced real sampling + exact-formula validation panel + zero-leakage)
# ---------------------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    run_name: str = "flare_v2"
    ranker_init: str = DEFAULT_RANKER_INIT
    glacier_init: str = DEFAULT_GLACIER_INIT
    glacier_source: str = "inten_root_module"
    library: str = ""
    pool_a: str = ""
    library_keys: str = ""
    banned_keys: str = ""
    sim_exclude_keys: str = ""
    simulated_manifest: str = ""
    simulated_molecules: str = ""
    library_adduct_weights: str = "balanced_target"
    simulated_adduct_weights: str = "pos_mh:50,neg_mh:35,neg_formate:15"
    exact_formula_negatives: str = ""
    train_molecule_formulas: str = ""
    val_exact_formula_panel: str = ""
    out_dir: str = ""

    d_int: int = 128
    init_alpha: float = 0.5
    init_gamma: float = 0.10
    max_gamma: float = 0.30
    init_scale: float = 20.0
    aux_maxsim_weight: float = 0.20

    epochs: int = 36
    batch_size: int = 512
    synthetic_cap: float = 0.30
    simulated_cap: float = 0.6666667
    batch_mode: str = "mixed"
    condition_dropout: float = 0.0
    energy_dropout: float = 0.50
    intensity_transform: str = "linear"

    # Hard-negative curriculum (exact-formula constitutional isomers)
    hard_negatives: bool = True
    k_negatives: int = 3
    max_neg_per_batch: int = 512
    exact_pubchem_share: float = 0.50
    negative_library_share: float = 0.50
    curriculum_final_share: float = 0.35
    curriculum_lr_restart: float = 0.35
    curriculum_warmup_steps: int = 150

    # Differential LRs + head/backbone warmup + EMA
    lr_dreams: float = 3e-5
    lr_fourier_ext: float = 6e-5
    lr_graphormer: float = 6e-5
    lr_heads: float = 6e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 0  # optional full frozen-backbone epoch(s); when 0 uses head_warmup_steps
    head_warmup_steps: int = 250
    backbone_warmup_steps: int = 300
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    mixed_precision: bool = True

    # Validation & system
    n_val_molecules: int = 3000
    val_eval_rest_cap: int = 1000
    val_eval_syn_cap: int = 200
    val_max_spectra_per_mol: int = 12
    val_adduct_weights: str = "formate_equal"
    n_train_molecules: int | None = None
    n_simulated_molecules: int | None = None
    max_steps_per_epoch: int | None = None
    workers: int = 8
    worker_cache_size: int = 80000
    prefetch_depth: int = 8
    use_tf32: bool = True
    compile_dreams: bool = True
    compile_graphormer: bool = False
    seed: int = 0
    device: str = "auto"
    log_every: int = 50
    max_wall_seconds: float = 0.0
    resume: str = ""
    tiny_model_test: bool = False  # CPU unit/smoke tests only


def make_log(path: Path | None):
    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(line + "\n")

    return log


def cosine_decay(step: int, total: int, warmup: int = 0) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def lr_schedule_mult(
    step: int,
    total_steps: int,
    head_warmup: int,
    backbone_warmup: int,
    curriculum_start: int | None,
    curriculum_restart: float,
    curriculum_warmup: int,
) -> tuple[float, float]:
    """Return `(backbone_mult, head_mult)` at `step`."""
    if head_warmup > 0 and step < head_warmup:
        h_mult = (step + 1) / max(1, head_warmup)
        return 0.0, h_mult

    if curriculum_start is not None and step >= curriculum_start:
        s = step - curriculum_start
        if curriculum_warmup and s < curriculum_warmup:
            m = curriculum_restart * (s + 1) / curriculum_warmup
        else:
            m = curriculum_restart * cosine_decay(
                s - curriculum_warmup,
                max(1, total_steps - curriculum_start - curriculum_warmup),
            )
        return m, m

    s_post = step - head_warmup
    t_post = max(1, total_steps - head_warmup)
    base = cosine_decay(s_post, t_post, warmup=0)
    b_warm = min(1.0, (s_post + 1) / max(1, backbone_warmup)) if backbone_warmup > 0 else 1.0
    return base * b_warm, base


def epoch_batches(sampler: MoleculeSampler, sim_sampler: SubsetSampler | None, offset: int):
    if sim_sampler is None:
        for mols, rows in sampler.epoch():
            yield mols, rows, False
        return
    real, sim = sampler.epoch(), sim_sampler.epoch()
    for kind in interleave(sampler.batches_per_epoch(), sim_sampler.batches_per_epoch()):
        got = next(sim if kind else real, None)
        if got is not None:
            yield (got[0] + offset if kind else got[0]), got[1], bool(kind)


class FlareV2TrainingData:
    """Zero-leakage FLARE v2 data loader with 10-adduct balanced real sampling & exact-formula val panel."""

    def __init__(self, cfg: TrainConfig, log=print):
        t0 = time.time()
        self.banned = read_key_file(cfg.banned_keys)
        self.banned14 = {k[:14] for k in self.banned}
        if not self.banned:
            raise RuntimeError(f"banned_keys file is empty or missing: {cfg.banned_keys}")
        self.sim_exclude = read_key_file(cfg.sim_exclude_keys) if cfg.sim_exclude_keys else set()

        lib_path = Path(cfg.library)
        schema_names = set(pq.read_schema(lib_path).names)
        read_meta = ["molecule_key", "normalized_smiles"]
        if "exact_mass" in schema_names:
            read_meta.append("exact_mass")
        if "ingest_lib" in schema_names:
            read_meta.append("ingest_lib")
        if "inchikey14" in schema_names:
            read_meta.append("inchikey14")
        lib_tbl = pq.read_table(lib_path, columns=read_meta)
        row_keys = lib_tbl.column("molecule_key").to_pylist()
        row_smiles = lib_tbl.column("normalized_smiles").to_pylist()
        row_mass = lib_tbl.column("exact_mass").to_numpy(zero_copy_only=False) if "exact_mass" in schema_names else None
        row_ing = lib_tbl.column("ingest_lib").to_pylist() if "ingest_lib" in schema_names else None
        row_ik = lib_tbl.column("inchikey14").to_pylist() if "inchikey14" in schema_names else None

        smiles_of: dict[str, str] = {}
        mass_of: dict[str, float] = {}
        ik14_banned_keys: set[str] = set()
        e180_from_lib: dict[str, bool] = {}
        for i, (k, s) in enumerate(zip(row_keys, row_smiles)):
            if k not in smiles_of and s:
                smiles_of[k] = s
                if row_mass is not None:
                    mass_of[k] = float(row_mass[i])
            if row_ing is not None:
                e180_from_lib[k] = e180_from_lib.get(k, True) and (row_ing[i] == "enveda-180")
            if row_ik is not None and row_ik[i] and str(row_ik[i])[:14] in self.banned14:
                ik14_banned_keys.add(k)

        if ik14_banned_keys:
            self.banned |= ik14_banned_keys
            self.banned14 = {k[:14] for k in self.banned}

        all_lib_keys = set(smiles_of.keys())
        kept = sorted((k for k in all_lib_keys if k not in self.banned and k[:14] not in self.banned14), key=key_hash)
        val_keys_raw = kept[: cfg.n_val_molecules]
        train_keys_raw = (
            kept[cfg.n_val_molecules :]
            if cfg.n_train_molecules is None
            else kept[cfg.n_val_molecules : cfg.n_val_molecules + cfg.n_train_molecules]
        )

        # Enforce simulable_smiles on all real train + val molecules
        cand_lib_keys = train_keys_raw + val_keys_raw
        canon_list = filter_simulable_parallel([smiles_of[k] for k in cand_lib_keys], processes=max(cfg.workers, 1))
        canon_of: dict[str, str] = {}
        for k, cs in zip(cand_lib_keys, canon_list):
            if cs is not None:
                canon_of[k] = cs

        train_keys = [k for k in train_keys_raw if k in canon_of]
        val_keys = [k for k in val_keys_raw if k in canon_of]
        dropped_unsim = len(cand_lib_keys) - (len(train_keys) + len(val_keys))

        if cfg.library_keys and Path(cfg.library_keys).is_file():
            lk = pq.read_table(cfg.library_keys)
            e180 = {
                k
                for k, e in zip(
                    lk.column("molecule_key").to_pylist(),
                    lk.column("enveda180_only").to_numpy(zero_copy_only=False),
                )
                if e
            }
        else:
            e180 = {k for k, fl in e180_from_lib.items() if fl}

        # Load scrubbed simulated molecules
        self.n_library_train = len(train_keys)
        val_set = set(val_keys)
        val14 = {k[:14] for k in val_keys}
        sim_keys: list[str] = []
        sim_sources: list[tuple[str, Path]] = []
        if cfg.simulated_manifest and Path(cfg.simulated_manifest).is_file():
            sim_sources, sim_mol_path = resolve_simulated_manifest(
                Path(cfg.simulated_manifest), cfg.simulated_molecules
            )
            st = pq.read_table(sim_mol_path, columns=["molecule_key", "smiles", "exact_mass"])
            s_keys = st.column("molecule_key").to_pylist()
            s_smis = st.column("smiles").to_pylist()
            s_mass = st.column("exact_mass").to_numpy(zero_copy_only=False)
            lib14 = {k[:14] for k in all_lib_keys}
            filtered_sim = [
                (k, s, float(m))
                for k, s, m in zip(s_keys, s_smis, s_mass)
                if k not in self.banned
                and k[:14] not in self.banned14
                and k not in self.sim_exclude
                and k not in all_lib_keys
                and k[:14] not in lib14
                and k not in val_set
                and k[:14] not in val14
            ]
            if cfg.n_simulated_molecules is not None:
                filtered_sim = filtered_sim[: cfg.n_simulated_molecules]
            for k, s, m in filtered_sim:
                sim_keys.append(k)
                canon_of[k] = s
                mass_of[k] = m
            train_keys = train_keys + sim_keys

        # Hard zero-leakage runtime assertions on train & val!
        self.leakage_audit: dict[str, Any] = {
            "banned_total": len(self.banned),
            "banned14_total": len(self.banned14),
            "real_train": assert_zero_leakage("real_train", train_keys[: self.n_library_train], self.banned, self.banned14),
            "sim_train": assert_zero_leakage("sim_train", sim_keys, self.banned, self.banned14),
            "val": assert_zero_leakage("val", val_keys, self.banned, self.banned14),
            "train_vs_val_overlap": 0,
        }
        tv_overlap = sum(1 for k in train_keys if k in val_set or k[:14] in val14)
        if tv_overlap > 0:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: train_vs_val overlap={tv_overlap}")

        self.molecules = train_keys + val_keys
        self.smiles = [canon_of[k] for k in self.molecules]
        self.n_train = len(train_keys)
        self.n_val = len(val_keys)
        self.index = {k: i for i, k in enumerate(self.molecules)}
        self.synthetic = np.fromiter((k in e180 for k in self.molecules), bool, len(self.molecules))
        self.simulated = np.zeros(len(self.molecules), bool)
        self.simulated[self.n_library_train : self.n_train] = True

        if any(k not in mass_of for k in self.molecules):
            from rdkit import Chem
            from rdkit.Chem.Descriptors import ExactMolWt

            for k, s in zip(self.molecules, self.smiles):
                if k not in mass_of:
                    mol = Chem.MolFromSmiles(s)
                    mass_of[k] = float(ExactMolWt(mol)) if mol is not None else 0.0
        self.masses = np.array([mass_of[k] for k in self.molecules], dtype=np.float64)

        log(
            f"molecules: {self.n_library_train:,} real train + {len(sim_keys):,} sim train + {self.n_val:,} val "
            f"(banned={len(self.banned):,}, dropped_unsimulable={dropped_unsim}, runtime_leakage=0)"
        )

        # Load real + simulated spectra into flat SpectrumStore
        keep_real = set(self.molecules[: self.n_library_train]) | val_set
        mask_real = np.fromiter((k in keep_real for k in row_keys), bool, len(row_keys))
        real_parts: list[SpectrumStore] = []
        start = 0
        pf = pq.ParquetFile(lib_path)
        for b in pf.iter_batches(batch_size=100_000, columns=LIBRARY_COLUMNS):
            m = mask_real[start : start + b.num_rows]
            start += b.num_rows
            if not m.any():
                continue
            t = pa.Table.from_batches([b]) if m.all() else pa.Table.from_batches([b]).filter(pa.array(m))
            real_parts.append(SpectrumStore.from_arrow(t, self.index, intensity_transform=cfg.intensity_transform))
        self.store = SpectrumStore.concat(real_parts)
        n_lib_spectra = self.store.n
        log(f"real spectra loaded: {n_lib_spectra:,} rows, {len(self.store.mz):,} peaks ({time.time() - t0:.1f} s)")

        self.sim_row_sampling = None
        if sim_keys and sim_sources:
            keep_sim = set(sim_keys)
            sim_parts: list[SpectrumStore] = []
            src_parts: list[np.ndarray] = []
            per_src: dict[str, int] = {}
            t_sim = time.time()
            for src_i, (src_name, src_path) in enumerate(sim_sources):
                cnt = 0
                f_sim = pq.ParquetFile(src_path)
                for b in f_sim.iter_batches(batch_size=200_000, columns=LIBRARY_COLUMNS):
                    t = pa.Table.from_batches([b])
                    m = np.fromiter((k in keep_sim for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
                    if not m.any():
                        continue
                    t = t if m.all() else t.filter(pa.array(m))
                    st_part = SpectrumStore.from_arrow(t, self.index, intensity_transform=cfg.intensity_transform)
                    sim_parts.append(st_part)
                    src_parts.append(np.full(st_part.n, src_i, dtype=np.int16))
                    cnt += st_part.n
                per_src[src_name] = cnt
            sim_store = SpectrumStore.concat(sim_parts)
            sim_src_ids = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int16)
            self.store = SpectrumStore.concat([self.store, sim_store])
            del sim_store, sim_parts, src_parts
            log(f"simulated spectra loaded: {self.store.n - n_lib_spectra:,} rows {per_src} ({time.time() - t_sim:.1f} s)")
            self.rows = self.store.rows_by_molecule(len(self.molecules))
            w_map = parse_adduct_weights(cfg.simulated_adduct_weights, [n for n, _ in sim_sources])
            if w_map is not None:
                full_groups = np.full(self.store.n, -1, dtype=np.int64)
                full_groups[n_lib_spectra:] = sim_src_ids
                self.sim_row_sampling = build_row_sampling_cdfs(
                    self.rows[self.n_library_train : self.n_train], full_groups, w_map, len(sim_sources)
                )
                log(f"simulated weighted sampling: {cfg.simulated_adduct_weights}")
        else:
            self.rows = self.store.rows_by_molecule(len(self.molecules))

        # Balanced real-library 10-adduct sampling (Wave C1 winning recipe!)
        self.lib_row_sampling = None
        if cfg.library_adduct_weights and self.n_library_train > 0:
            lib_w_map = parse_library_adduct_weights(cfg.library_adduct_weights)
            if lib_w_map is not None:
                self.lib_row_sampling = build_row_sampling_cdfs(
                    self.rows[: self.n_library_train], self.store.adduct, lib_w_map, len(ADDUCT_VOCAB)
                )
                log(f"real-library weighted 10-adduct sampling: {cfg.library_adduct_weights}")

        # Build held-out validation windows (prefer exact-formula panel, fallback pool_A)
        self.val_eval_mols: np.ndarray = np.zeros(0, dtype=np.int64)
        self.val_windows: list[tuple[list[int], list[bool]]] = []
        self.val_cand_smiles: list[str] = []
        self.val_source: str = "none"
        self._build_validation_windows(cfg, log)

        # Exact-formula constitutional isomer hard negatives (strictly excluding banned AND val!)
        self.exact_sampler: ExactFormulaGraphSampler | None = None
        if cfg.exact_formula_negatives and Path(cfg.exact_formula_negatives).is_file():
            exneg_p = Path(cfg.exact_formula_negatives)
            tmf_p = Path(cfg.train_molecule_formulas) if cfg.train_molecule_formulas else exneg_p.with_name("train_molecule_formulas.parquet")
            # Pass banned | val_set so ExactFormulaGraphSampler ALSO hard-asserts 0 val overlap!
            neg_ban = self.banned | val_set
            neg_ban14 = self.banned14 | val14
            self.exact_sampler = ExactFormulaGraphSampler.load(
                exneg_p,
                tmf_p,
                self.molecules[: self.n_train],
                neg_ban,
                neg_ban14,
                log=log,
            )
            self.leakage_audit["exact_formula_negatives"] = self.exact_sampler.summary["runtime_leakage"]

        log(f"FlareV2TrainingData ready in {time.time() - t0:.1f} s")

    def _select_val_eval_mols(self, eligible_val_idx: np.ndarray, rest_cap: int, syn_cap: int) -> np.ndarray:
        """Select validation molecules prioritizing 100% of rare/negative-adduct `rest` molecules up to `rest_cap`."""
        if len(eligible_val_idx) == 0:
            return np.zeros(0, dtype=np.int64)
        syn_flag = self.synthetic[eligible_val_idx]
        rest_all = eligible_val_idx[~syn_flag]
        syn_all = eligible_val_idx[syn_flag]

        # Prioritize molecules carrying rare/negative target adducts so every adduct slice has full statistical power
        rare_aids = {ADDUCT_VOCAB.index(a) for a in RARE_ADDUCTS}
        has_rare = np.array(
            [any(int(a) in rare_aids for a in self.store.adduct[self.rows[int(m)]].tolist()) for m in rest_all.tolist()],
            dtype=bool,
        )
        rest_rare = rest_all[has_rare]
        rest_other = rest_all[~has_rare]
        rest_ordered = np.concatenate([rest_rare, rest_other])
        rest_sel = rest_ordered[:rest_cap] if rest_cap > 0 else rest_ordered
        syn_sel = syn_all[:syn_cap] if syn_cap > 0 else syn_all
        return np.concatenate([rest_sel, syn_sel])

    def _build_validation_windows(self, cfg: TrainConfig, log) -> None:
        if self.n_val == 0:
            return
        panel_p = Path(cfg.val_exact_formula_panel) if cfg.val_exact_formula_panel else None
        if panel_p is not None and panel_p.is_file():
            self.val_source = "exact_formula_panel"
            tbl = pq.read_table(panel_p, columns=["molecule_key", "candidate_key", "smiles", "is_answer"])
            m_ks = tbl.column("molecule_key").to_pylist()
            c_ks = tbl.column("candidate_key").to_pylist()
            smis = tbl.column("smiles").to_pylist()
            is_a = tbl.column("is_answer").to_numpy(zero_copy_only=False).astype(bool)

            # Assert 0 banned overlap in validation panel
            assert_zero_leakage("val_exact_formula_panel", c_ks, self.banned, self.banned14)

            val_key_to_idx = {self.molecules[i]: i for i in range(self.n_train, self.n_train + self.n_val)}
            by_mol: dict[int, list[tuple[str, str, bool]]] = {}
            for mk, ck, smi, ans in zip(m_ks, c_ks, smis, is_a.tolist()):
                mi = val_key_to_idx.get(mk)
                if mi is None:
                    continue
                by_mol.setdefault(mi, []).append((ck, smi, bool(ans)))

            eligible = np.array(sorted(by_mol.keys()), dtype=np.int64)
            self.val_eval_mols = self._select_val_eval_mols(eligible, cfg.val_eval_rest_cap, cfg.val_eval_syn_cap)

            cand_key_to_cid: dict[str, int] = {}
            cand_raw_smis: list[str] = []
            raw_windows: list[tuple[list[int], list[bool]]] = []
            for mi in self.val_eval_mols.tolist():
                cids: list[int] = []
                flags: list[bool] = []
                for ck, smi, ans in sorted(by_mol[mi], key=lambda x: x[0]):
                    cid = cand_key_to_cid.get(ck)
                    if cid is None:
                        cid = len(cand_raw_smis)
                        cand_key_to_cid[ck] = cid
                        cand_raw_smis.append(smi)
                    cids.append(cid)
                    flags.append(ans)
                raw_windows.append((cids, flags))

            val_canon = filter_simulable_parallel(cand_raw_smis, processes=max(cfg.workers, 1))
            old_to_new: dict[int, int] = {}
            for oid, cs in enumerate(val_canon):
                if cs is not None:
                    old_to_new[oid] = len(self.val_cand_smiles)
                    self.val_cand_smiles.append(cs)
            for cids, flags in raw_windows:
                nc, nf = [], []
                for c, fl in zip(cids, flags):
                    nid = old_to_new.get(c)
                    if nid is not None:
                        nc.append(nid)
                        nf.append(fl)
                self.val_windows.append((nc, nf))
            self.leakage_audit["val_exact_formula_panel"] = 0
            log(
                f"validation exact-formula panel: {len(self.val_eval_mols):,} mols "
                f"({int((~self.synthetic[self.val_eval_mols]).sum()):,} rest, {int(self.synthetic[self.val_eval_mols].sum()):,} e180), "
                f"{len(self.val_cand_smiles):,} unique simulable cands, "
                f"median window {np.median([len(w[0]) for w in self.val_windows]) if self.val_windows else 0:.0f}"
            )
            return

        # Fallback: pool_A mass windows (used in minimal synthetic tests if no panel provided)
        pool_p = Path(cfg.pool_a) if cfg.pool_a else None
        if pool_p is None or not pool_p.is_file():
            return
        self.val_source = "pool_a"
        pool_tbl = pq.read_table(pool_p, columns=["molecule_key", "smiles", "exact_mass"])
        p_mass = pool_tbl.column("exact_mass").to_numpy(zero_copy_only=False).astype(np.float64)
        p_keys = pool_tbl.column("molecule_key").to_pylist()
        p_smis = pool_tbl.column("smiles").to_pylist()
        order_p = np.argsort(p_mass, kind="stable")
        p_mass = p_mass[order_p]
        p_keys = [p_keys[i] for i in order_p.tolist()]
        p_smis = [p_smis[i] for i in order_p.tolist()]

        all_val_idx = np.arange(self.n_train, self.n_train + self.n_val, dtype=np.int64)
        self.val_eval_mols = self._select_val_eval_mols(all_val_idx, cfg.val_eval_rest_cap, cfg.val_eval_syn_cap)
        v_masses = self.masses[self.val_eval_mols]
        lo = np.searchsorted(p_mass, v_masses * (1.0 - 5.0 * 1e-6))
        hi = np.searchsorted(p_mass, v_masses * (1.0 + 5.0 * 1e-6))

        cand_key_to_cid = {}
        cand_raw_smis = []
        raw_windows = []
        for m_idx, a, b in zip(self.val_eval_mols.tolist(), lo.tolist(), hi.tolist()):
            own_k = self.molecules[m_idx]
            bucket: dict[str, tuple[str, bool]] = {}
            for r in range(a, b):
                pk = p_keys[r]
                if pk != own_k and (pk in self.banned or pk[:14] in self.banned14):
                    continue
                bucket[pk] = (p_smis[r], pk == own_k)
            if own_k not in bucket:
                bucket[own_k] = (self.smiles[m_idx], True)
            cids, flags = [], []
            for pk in sorted(bucket.keys()):
                smi, fl = bucket[pk]
                cid = cand_key_to_cid.get(pk)
                if cid is None:
                    cid = len(cand_raw_smis)
                    cand_key_to_cid[pk] = cid
                    cand_raw_smis.append(smi)
                cids.append(cid)
                flags.append(fl)
            raw_windows.append((cids, flags))

        val_canon = filter_simulable_parallel(cand_raw_smis, processes=max(cfg.workers, 1))
        old_to_new = {}
        for oid, cs in enumerate(val_canon):
            if cs is not None:
                old_to_new[oid] = len(self.val_cand_smiles)
                self.val_cand_smiles.append(cs)
        for cids, flags in raw_windows:
            nc, nf = [], []
            for c, fl in zip(cids, flags):
                nid = old_to_new.get(c)
                if nid is not None:
                    nc.append(nid)
                    nf.append(fl)
            self.val_windows.append((nc, nf))
        log(
            f"validation pool_A windows: {len(self.val_eval_mols):,} mols, "
            f"{len(self.val_cand_smiles):,} unique simulable cands"
        )


# ---------------------------------------------------------------------------------------------------
# Deterministic Multi-Spectrum FP32 Non-TF32 Validation (10-adduct & polarity stratified!)
# ---------------------------------------------------------------------------------------------------

def _deterministic_val_rows_for_mol(
    rows: np.ndarray,
    adducts: np.ndarray,
    max_per_mol: int,
) -> np.ndarray:
    """Deterministically pick up to `max_per_mol` spectra for a validation molecule, guaranteeing
    at least 1 spectrum for every distinct target adduct present on that molecule (zero RNG!)."""
    if max_per_mol <= 0 or len(rows) <= max_per_mol:
        return rows
    # Group by adduct preserving file order; round-robin pick across distinct adducts
    by_ad: dict[int, list[int]] = {}
    for r in rows.tolist():
        by_ad.setdefault(int(adducts[r]), []).append(r)
    chosen: list[int] = []
    # Prioritize target 10 adducts first in deterministic order
    target_order = [ADDUCT_VOCAB.index(a) for a in TARGET_10_ADDUCTS if ADDUCT_VOCAB.index(a) in by_ad]
    other_order = [a for a in sorted(by_ad.keys()) if a not in set(target_order)]
    ad_order = target_order + other_order
    round_i = 0
    while len(chosen) < max_per_mol:
        added = False
        for aid in ad_order:
            lst = by_ad[aid]
            if round_i < len(lst):
                chosen.append(lst[round_i])
                added = True
                if len(chosen) >= max_per_mol:
                    break
        if not added:
            break
        round_i += 1
    return np.array(chosen, dtype=np.int64)


@torch.no_grad()
def validate(
    model: FlareMaxSimModel,
    data: FlareV2TrainingData,
    val_cand_graphs: list[dict[str, Any]],
    device: torch.device,
    *,
    spec_batch_size: int = 256,
    mol_batch_size: int = 256,
    max_spectra_per_mol: int = 12,
    adduct_weights_preset: str = "formate_equal",
) -> dict[str, Any]:
    """Deterministic FP32 (TF32 OFF, autocast OFF) multi-spectrum validation across
    Combined, MaxSim-only, P2A, A2P, Global, polarities, and all 10 competition adducts."""
    was_training = [(m, m.training) for m in model.modules()]
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    prev_ff_bf16 = model.spec_encoder.ff_fourier_bf16
    prev_spec_compiled = dict(model.spec_encoder._compiled)
    prev_mol_compiled = dict(model.mol_encoder._compiled)
    model.eval()
    model.spec_encoder.ff_fourier_bf16 = False
    model.spec_encoder._compiled.clear()
    model.mol_encoder._compiled.clear()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        mols = data.val_eval_mols
        n_q = len(mols)
        if n_q == 0 or not val_cand_graphs:
            empty_m = {"n": 0, "mrr@25": 0.0, "hit@1": 0.0, "hit@25": 0.0}
            return {
                "val_source": data.val_source,
                "n": 0,
                "n_rest": 0,
                "n_enveda180": 0,
                "spectra_evaluated": 0,
                "adduct_weights_preset": adduct_weights_preset,
                "scalars": model.scorer.scalar_values(),
                "by_polarity": {"pos_only": dict(empty_m), "neg_only": dict(empty_m), "dual": dict(empty_m)},
                "by_adduct_10": {a: {"n": 0, "mrr@25": 0.0, "hit@1": 0.0} for a in TARGET_10_ADDUCTS},
                **{
                    m: {"overall": dict(empty_m), "rest": dict(empty_m), "enveda180": dict(empty_m)}
                    for m in ("combined", "maxsim", "p2a", "a2p", "global")
                },
            }

        ad_tbl = contrastive.resolve_adduct_weights(adduct_weights_preset)
        per_mol_rows = [
            _deterministic_val_rows_for_mol(data.rows[int(m)], data.store.adduct, max_spectra_per_mol)
            for m in mols.tolist()
        ]
        lengths = np.fromiter((len(r) for r in per_mol_rows), dtype=np.int64, count=n_q)
        mol_off = np.concatenate([[0], np.cumsum(lengths)])
        all_rows = np.concatenate(per_mol_rows)
        all_aids = data.store.adduct[all_rows]
        all_ad_names = [ADDUCT_VOCAB[int(a)] for a in all_aids.tolist()]
        all_w = np.array([float(ad_tbl.get(a, contrastive.DEFAULT_ADDUCT_WEIGHT)) for a in all_ad_names], dtype=np.float32)

        # 1. Encode all selected validation query spectra in strict FP32 (autocast OFF, TF32 OFF)
        spec_outputs: list[dict[str, torch.Tensor]] = []
        with torch.autocast(device_type=device.type, enabled=False):
            for i in range(0, len(all_rows), spec_batch_size):
                sb = move_spec_batch(
                    data.store.batch(all_rows[i : i + spec_batch_size], condition_dropout=0.0, energy_dropout=0.0),
                    device,
                )
                so = model.encode_spectra(sb)
                spec_outputs.append({k: v.detach().cpu() for k, v in so.items()})

        max_p = max(int(so["peak_tokens"].shape[1]) for so in spec_outputs)
        d = int(spec_outputs[0]["peak_tokens"].shape[2])
        n_s = len(all_rows)
        all_p = torch.zeros((n_s, max_p, d), dtype=torch.float32)
        all_pm = torch.zeros((n_s, max_p), dtype=torch.bool)
        all_pw = torch.zeros((n_s, max_p), dtype=torch.float32)
        all_pg = torch.zeros((n_s, d), dtype=torch.float32)
        cur = 0
        for so in spec_outputs:
            b, np_c, _ = so["peak_tokens"].shape
            all_p[cur : cur + b, :np_c] = so["peak_tokens"]
            all_pm[cur : cur + b, :np_c] = so["peak_mask"]
            all_pw[cur : cur + b, :np_c] = so["peak_weights"]
            all_pg[cur : cur + b] = so["global_vec"]
            cur += b

        # 2. Encode all unique validation candidate molecules in strict FP32
        n_c = len(val_cand_graphs)
        order_c = sorted(range(n_c), key=lambda i: int(val_cand_graphs[i]["num_atoms"]))
        cand_atom_tok: list[torch.Tensor | None] = [None] * n_c
        cand_glob = torch.zeros((n_c, d), dtype=torch.float32)
        with torch.autocast(device_type=device.type, enabled=False):
            for i in range(0, n_c, mol_batch_size):
                idxs = order_c[i : i + mol_batch_size]
                gb_cpu = collate_compact_graphs([val_cand_graphs[j] for j in idxs])
                validate_compact_graph_batch(gb_cpu)
                mo = model.encode_molecules(move_graph_batch(gb_cpu, device))
                at_cpu = mo["atom_tokens"].detach().cpu().to(torch.float16)
                gv_cpu = mo["global_vec"].detach().cpu().float()
                for k_i, cid in enumerate(idxs):
                    na = int(val_cand_graphs[cid]["num_atoms"])
                    cand_atom_tok[cid] = at_cpu[k_i, :na]
                    cand_glob[cid] = gv_cpu[k_i]

        # 3. Score each validation molecule (multi-spectrum adduct-weighted pooled + per-adduct breakdown!)
        alpha = float(model.scorer.alpha.detach().item())
        gamma = float(model.scorer.gamma.detach().item())
        modes = ("combined", "maxsim", "p2a", "a2p", "global")
        rr_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
        h1_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
        h25_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
        adduct_rr: dict[str, list[float]] = {a: [] for a in TARGET_10_ADDUCTS}
        adduct_h1: dict[str, list[float]] = {a: [] for a in TARGET_10_ADDUCTS}
        target_aid_to_name = {ADDUCT_VOCAB.index(a): a for a in TARGET_10_ADDUCTS}

        with torch.autocast(device_type=device.type, enabled=False):
            for j in range(n_q):
                cids, is_self = data.val_windows[j]
                if not cids or not any(is_self):
                    continue
                s0, s1 = int(mol_off[j]), int(mol_off[j + 1])
                if s1 <= s0:
                    continue
                k_w = len(cids)
                max_na = max(int(val_cand_graphs[c]["num_atoms"]) for c in cids)
                a_tok = torch.zeros((k_w, max_na, d), dtype=torch.float32)
                a_msk = torch.zeros((k_w, max_na), dtype=torch.bool)
                for ci, c in enumerate(cids):
                    t = cand_atom_tok[c]
                    assert t is not None
                    na = int(t.shape[0])
                    a_tok[ci, :na] = t.float()
                    a_msk[ci, :na] = True
                a_glb = cand_glob[cids]

                pm_j = all_pm[s0:s1]
                col_any = pm_j.any(dim=0)
                last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                res = model.scorer.score_all_pairs(
                    all_p[s0:s1, :last_p].to(device),
                    pm_j[:, :last_p].to(device),
                    all_pw[s0:s1, :last_p].to(device),
                    all_pg[s0:s1].to(device),
                    a_tok.to(device),
                    a_msk.to(device),
                    a_glb.to(device),
                    chunk_m=256,
                )
                w_j = all_w[s0:s1]
                self_arr = np.asarray(is_self, dtype=bool)
                for mode, key in (("combined", "score"), ("maxsim", "maxsim"), ("p2a", "p2a"), ("a2p", "a2p"), ("global", "global")):
                    mat = res[key].detach().cpu().numpy().astype(np.float32)  # (S_j, K_w)
                    sc = contrastive.weighted_mean(mat, w_j, capped=False)
                    sc = np.where(np.isfinite(sc), sc, -np.inf)
                    ord_s = np.argsort(-sc, kind="stable")
                    rk = int(np.flatnonzero(self_arr[ord_s])[0]) + 1
                    if rk <= 25:
                        rr_map[mode][j] = 1.0 / rk
                        h25_map[mode][j] = 1.0
                    if rk == 1:
                        h1_map[mode][j] = 1.0
                    if mode == "combined":
                        # Per-adduct retrieval on this molecule's distinct target adducts
                        aids_j = all_aids[s0:s1]
                        for aid_u in np.unique(aids_j).tolist():
                            aname = target_aid_to_name.get(int(aid_u))
                            if aname is None:
                                continue
                            sub_m = aids_j == aid_u
                            sc_ad = mat[sub_m].mean(axis=0)
                            sc_ad = np.where(np.isfinite(sc_ad), sc_ad, -np.inf)
                            ord_ad = np.argsort(-sc_ad, kind="stable")
                            rk_ad = int(np.flatnonzero(self_arr[ord_ad])[0]) + 1
                            adduct_rr[aname].append(1.0 / rk_ad if rk_ad <= 25 else 0.0)
                            adduct_h1[aname].append(1.0 if rk_ad == 1 else 0.0)

        syn = data.synthetic[mols]
        pol_code = np.array(
            [1 if _adduct_polarity(a) == "positive" else (-1 if _adduct_polarity(a) == "negative" else 0) for a in ADDUCT_VOCAB],
            dtype=np.int8,
        )
        has_pos = np.zeros(n_q, dtype=bool)
        has_neg = np.zeros(n_q, dtype=bool)
        for j, m in enumerate(mols.tolist()):
            pc = pol_code[data.store.adduct[data.rows[int(m)]]]
            has_pos[j] = bool((pc > 0).any())
            has_neg[j] = bool((pc < 0).any())
        pol_masks = {
            "pos_only": has_pos & ~has_neg,
            "neg_only": has_neg & ~has_pos,
            "dual": has_pos & has_neg,
        }

        def _summ(mode_k: str, mask: np.ndarray) -> dict[str, Any]:
            n = int(mask.sum())
            return {
                "n": n,
                "mrr@25": round(float(rr_map[mode_k][mask].mean()), 4) if n else 0.0,
                "hit@1": round(float(h1_map[mode_k][mask].mean()), 4) if n else 0.0,
                "hit@25": round(float(h25_map[mode_k][mask].mean()), 4) if n else 0.0,
            }

        out: dict[str, Any] = {
            "val_source": data.val_source,
            "n": int(n_q),
            "n_rest": int((~syn).sum()),
            "n_enveda180": int(syn.sum()),
            "spectra_evaluated": int(n_s),
            "adduct_weights_preset": adduct_weights_preset,
            "scalars": {
                "alpha": round(alpha, 4),
                "gamma": round(gamma, 4),
                "scale": round(float(model.scorer.scale.detach().item()), 3),
            },
            "by_polarity": {pn: _summ("combined", pm) for pn, pm in pol_masks.items()},
            "by_adduct_10": {
                a: {
                    "n": len(adduct_rr[a]),
                    "mrr@25": round(float(np.mean(adduct_rr[a])), 4) if adduct_rr[a] else 0.0,
                    "hit@1": round(float(np.mean(adduct_h1[a])), 4) if adduct_h1[a] else 0.0,
                }
                for a in TARGET_10_ADDUCTS
            },
        }
        for mode in modes:
            out[mode] = {
                "overall": _summ(mode, np.ones(n_q, dtype=bool)),
                "rest": _summ(mode, ~syn),
                "enveda180": _summ(mode, syn),
            }
        return out
    finally:
        model.spec_encoder.ff_fourier_bf16 = prev_ff_bf16
        model.spec_encoder._compiled.clear()
        model.spec_encoder._compiled.update(prev_spec_compiled)
        model.mol_encoder._compiled.clear()
        model.mol_encoder._compiled.update(prev_mol_compiled)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        for mod, tr in was_training:
            mod.train(tr)


def gpu_stats() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "n/a"


def build_model_and_opt(
    cfg: TrainConfig,
    device: torch.device,
    log,
) -> tuple[FlareMaxSimModel, torch.optim.Optimizer, dict[str, Any]]:
    if cfg.tiny_model_test:
        model = FlareMaxSimModel.build(
            d_int=32,
            dreams_args={
                "d_fourier": 48, "d_peak": 16, "n_layers": 2, "n_heads": 4,
                "ff_fourier_depth": 2, "ff_fourier_d": 32, "fourier_strategy": "voronov_et_al",
                "fourier_num_freqs": 32, "fourier_min_freq": 1e-3,
            },
            graphormer_args={
                "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30,
                "num_spatial": 1025, "num_edge_dis": 10, "edge_type": "multi_hop",
                "multi_hop_max_dist": 10, "num_encoder_layers": 2, "embedding_dim": 32,
                "ffn_embedding_dim": 64, "num_attention_heads": 4,
                "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
            },
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            mixed_precision=cfg.mixed_precision,
        )
        init_info: dict[str, Any] = {"tiny_model_test": True}
    elif cfg.ranker_init or cfg.glacier_init:
        r_p = Path(cfg.ranker_init)
        g_p = Path(cfg.glacier_init)
        if not r_p.is_file():
            raise FileNotFoundError(
                f"FLARE v2 --ranker-init checkpoint not found: {r_p} (never falling back silently!)"
            )
        if not g_p.is_file():
            raise FileNotFoundError(
                f"FLARE v2 --glacier-init checkpoint not found: {g_p} "
                "(pass --glacier-init /home/dean/mass-spec/build/glacier/s3_arm3.pt explicitly if using GLACIER v1)"
            )
        model, init_info = FlareMaxSimModel.from_pretrained(
            r_p,
            g_p,
            d_int=cfg.d_int,
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            mixed_precision=cfg.mixed_precision,
            glacier_source=cfg.glacier_source,
        )
        r_loaded = int(init_info["ranker_init"]["loaded_tensors"])
        g_loaded = int(init_info["glacier_init"]["loaded_tensors"])
        if r_loaded != 69:
            raise RuntimeError(f"Expected 69/69 ranker tensors, got {r_loaded}")
        if g_loaded != 69:
            raise RuntimeError(f"Expected 69/69 glacier tensors, got {g_loaded}")
        init_info["ranker_init"]["sha256"] = _file_sha256(r_p)
        init_info["glacier_init"]["sha256"] = _file_sha256(g_p)
        log(
            f"Warm-start verified (weights_only=True, 0 missing/unexpected): "
            f"ranker={r_p.name} ({r_loaded}/69 tensors, sha256={init_info['ranker_init']['sha256'][:12]}...), "
            f"glacier={g_p.name} ({g_loaded}/69 tensors, mod={init_info['glacier_init']['source_module']}, "
            f"sha256={init_info['glacier_init']['sha256'][:12]}...)"
        )
    else:
        model = FlareMaxSimModel.build(
            d_int=cfg.d_int,
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            mixed_precision=cfg.mixed_precision,
        )
        init_info = {"scratch": True}

    model.to(device)
    is_cuda = device.type == "cuda"
    model.configure_fast_path(
        sparse_front_end=True,
        ff_fourier_bf16=is_cuda,
        use_sdpa=True,
        compile_dreams=bool(cfg.compile_dreams and is_cuda),
        compile_graphormer=bool(cfg.compile_graphormer and is_cuda),
    )

    groups = build_parameter_groups(model, cfg)
    log(
        "param groups: "
        + ", ".join(
            f"{g['name']}(lr={g['lr']:g},wd={g['weight_decay']:g},{sum(p.numel() for p in g['params']):,})"
            for g in groups
        )
    )
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=is_cuda)
    return model, opt, init_info


def _save_resume_state(
    path: Path,
    *,
    epoch: int,
    step: int,
    best_mrr: float,
    best_epoch: int,
    best_ema_mrr: float,
    best_ema_epoch: int,
    model: FlareMaxSimModel,
    opt: torch.optim.Optimizer,
    ema: ModelEMA | None,
    rng: np.random.Generator,
    rng_sim: np.random.Generator | None,
    record: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "step": int(step),
        "best_mrr": float(best_mrr),
        "best_epoch": int(best_epoch),
        "best_ema_mrr": float(best_ema_mrr),
        "best_ema_epoch": int(best_ema_epoch),
        "model_state_dict": {
            _clean_state_key(k): v.detach().cpu() for k, v in model.state_dict().items()
        },
        "optimizer_state_dict": opt.state_dict(),
        "ema_shadow": ({k: v.detach().cpu() for k, v in ema.shadow.items()} if ema is not None else None),
        "ema_num_updates": (int(ema.num_updates) if ema is not None else 0),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy_rng_state": rng.bit_generator.state,
        "numpy_rng_sim_state": (rng_sim.bit_generator.state if rng_sim is not None else None),
        "record": record,
    }
    _atomic_torch_save(payload, path)


def run_benchmark(cfg: TrainConfig, batch_sizes: list[int], bench_steps: int = 60) -> dict[str, Any]:
    """Run compact GPU throughput, VRAM, GPU%, loss-drop, and validation benchmark."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_log(out_dir / "bench.log")
    device = torch.device(
        "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.use_tf32)
    log(f"=== FLARE v2 Throughput Benchmark on {device} ({gpu_stats()}) ===")

    data = FlareV2TrainingData(cfg, log=log)
    raw_val_graphs = featurize_smiles_parallel(data.val_cand_smiles, processes=max(cfg.workers, 1), canonicalized=True, log=log)
    if any(g is None for g in raw_val_graphs):
        bad_n = sum(1 for g in raw_val_graphs if g is None)
        raise RuntimeError(f"Expected 100% simulable val_cand_smiles, got {bad_n} unsimulable graph(s)")
    val_cand_graphs = [g for g in raw_val_graphs if g is not None]

    featurizer = ParallelGraphFeaturizer(workers=cfg.workers, cache_size_per_worker=cfg.worker_cache_size)
    featurizer.start()
    results: dict[str, Any] = {"gpu": gpu_stats(), "leakage_audit": data.leakage_audit, "arms": {}}
    any_failed = False
    try:
        for bs in batch_sizes:
            for mode_name, with_neg, max_neg in (
                (f"B{bs}_normal", False, 0),
                (f"B{bs}_curr_neg{cfg.max_neg_per_batch}", True, cfg.max_neg_per_batch),
            ):
                log(f"\n--- Benchmarking {mode_name} (B={bs}, neg={with_neg}, max_neg={max_neg}) ---")
                torch.manual_seed(cfg.seed)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                model, opt, _ = build_model_and_opt(cfg, device, log)
                ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None
                model.train()
                rng = np.random.default_rng(cfg.seed)
                rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
                n_lib = data.n_library_train
                sampler = MoleculeSampler(
                    data.rows[:n_lib], bs, rng, data.masses[:n_lib], data.synthetic[:n_lib],
                    cfg.synthetic_cap, cfg.batch_mode, row_sampling=data.lib_row_sampling,
                )
                sim_sampler = None
                if data.n_train > n_lib:
                    n_sim_ep = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
                    sim_sampler = SubsetSampler(
                        data.rows[n_lib : data.n_train], bs, rng_sim, data.masses[n_lib : data.n_train],
                        n_sim_ep, cfg.batch_mode, row_sampling=data.sim_row_sampling,
                    )

                n_warmup = min(10, max(2, bench_steps // 4))
                n_total = bench_steps if not with_neg else min(bench_steps, 40)
                raw_iter = epoch_batches(sampler, sim_sampler, n_lib)
                pending: collections.deque = collections.deque()

                def _enqueue_one() -> bool:
                    item = next(raw_iter, None)
                    if item is None:
                        return False
                    mols, rows, is_sim = item
                    step_rng = rng_sim if is_sim else rng
                    sb = data.store.batch(rows, cfg.condition_dropout, step_rng, cfg.energy_dropout)
                    pos_smis = [data.smiles[int(m)] for m in mols]
                    neg_smis: list[str] = []
                    if with_neg and data.exact_sampler is not None:
                        ex14 = {data.molecules[int(m)][:14] for m in mols}
                        ex14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols if data.exact_sampler.mol_ik14[int(m)]}
                        neg_smis = data.exact_sampler.sample_smiles(
                            mols, cfg.k_negatives, cfg.exact_pubchem_share,
                            0.0 if is_sim else cfg.negative_library_share,
                            step_rng, ex14, max_total_neg=max_neg,
                        )
                    fut = featurizer.submit(pos_smis, pos_canonicalized=True, neg_smiles=neg_smis)
                    pending.append((sb, fut, len(neg_smis)))
                    return True

                for _ in range(min(cfg.prefetch_depth, n_total)):
                    if not _enqueue_one():
                        break

                losses: list[float] = []
                wait_times: list[float] = []
                t_timed_start = None
                ok = True
                err_msg = ""
                try:
                    for step_i in range(n_total):
                        if not pending:
                            break
                        sb_cpu, fut, _ = pending.popleft()
                        if step_i + cfg.prefetch_depth < n_total:
                            _enqueue_one()
                        t_w0 = time.monotonic()
                        pos_gb_cpu, neg_gb_cpu = featurizer.resolve(fut, pin_memory=(device.type == "cuda"))
                        wait_times.append(time.monotonic() - t_w0)
                        if device.type == "cuda":
                            sb_cpu = pin_spec_batch(sb_cpu)
                        if step_i == n_warmup:
                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            t_timed_start = time.monotonic()
                        sb = move_spec_batch(sb_cpu, device, non_blocking=(device.type == "cuda"))
                        pos_gb = move_graph_batch(pos_gb_cpu, device, non_blocking=(device.type == "cuda"))
                        neg_gb = move_graph_batch(neg_gb_cpu, device, non_blocking=(device.type == "cuda")) if neg_gb_cpu is not None else None
                        with model.autocast(device):
                            so = model.encode_spectra(sb)
                            mo = model.encode_molecules(pos_gb)
                            nmo = model.encode_molecules(neg_gb) if neg_gb is not None else None
                        with torch.autocast(device_type=device.type, enabled=False):
                            loss, _ = model.contrastive_loss(so, mo, nmo, aux_maxsim_weight=cfg.aux_maxsim_weight)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                        opt.step()
                        if ema is not None:
                            ema.update(model)
                        losses.append(float(loss.detach().item()))
                except Exception as e:
                    ok = False
                    any_failed = True
                    err_msg = f"{type(e).__name__}: {e}"
                    log(f"  [{mode_name}] FAILED: {err_msg}")

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_timed = (time.monotonic() - t_timed_start) if t_timed_start is not None else 0.0
                timed_steps = max(1, len(losses) - n_warmup)
                s_per_step = t_timed / timed_steps if ok and t_timed > 0 else None
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                steps_per_ep = sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0)
                results["arms"][mode_name] = {
                    "ok": ok,
                    "error": err_msg,
                    "batch_size": bs,
                    "with_neg": with_neg,
                    "steps_per_epoch": int(steps_per_ep),
                    "s_per_step": round(s_per_step, 4) if s_per_step else None,
                    "samples_per_s": round(bs / s_per_step, 1) if s_per_step else None,
                    "peak_vram_gb": round(peak_gb, 2),
                    "mean_wait_ms": round(float(np.mean(wait_times[n_warmup:])) * 1000, 1) if len(wait_times) > n_warmup else None,
                    "loss_first5": round(float(np.mean(losses[:5])), 4) if losses else None,
                    "loss_last5": round(float(np.mean(losses[-5:])), 4) if losses else None,
                }
                log(f"  [{mode_name}] summary: {results['arms'][mode_name]}")
                del model, opt, ema
    finally:
        featurizer.close()

    _atomic_write_text(out_dir / "bench_results.json", json.dumps(_json_safe(results), indent=2) + "\n")
    log(f"BENCH_DONE -> {out_dir / 'bench_results.json'}")
    if any_failed:
        raise SystemExit(1)
    return results


def train(cfg: TrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_log(out_dir / "train.log")
    metrics_jsonl = out_dir / "metrics.jsonl"
    t_run0 = time.monotonic()

    def _write_jsonl(payload: dict[str, Any]) -> None:
        with open(metrics_jsonl, "a") as mf:
            mf.write(json.dumps(_json_safe(payload), allow_nan=False, default=str) + "\n")

    device = torch.device(
        "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.use_tf32)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    log(f"=== FLARE v2 Training: {cfg.run_name} on {device} ({gpu_stats()}) ===")
    log(
        f"config: epochs={cfg.epochs}, B={cfg.batch_size}, d_int={cfg.d_int}, sim_cap={cfg.simulated_cap:.3f}, "
        f"lib_adducts={cfg.library_adduct_weights}, cond_drop={cfg.condition_dropout}, e_drop={cfg.energy_dropout}, "
        f"ema={cfg.ema_decay}, hard_neg={cfg.hard_negatives}(k={cfg.k_negatives}, max_neg={cfg.max_neg_per_batch}, "
        f"share={cfg.curriculum_final_share}), lrs=(dreams={cfg.lr_dreams:g}, fx={cfg.lr_fourier_ext:g}, "
        f"graph={cfg.lr_graphormer:g}, heads={cfg.lr_heads:g}), aux_ms={cfg.aux_maxsim_weight}"
    )

    data = FlareV2TrainingData(cfg, log=log)

    t_vg = time.time()
    raw_val_graphs = featurize_smiles_parallel(data.val_cand_smiles, processes=max(cfg.workers, 1), canonicalized=True, log=log)
    if any(g is None for g in raw_val_graphs):
        bad_n = sum(1 for g in raw_val_graphs if g is None)
        raise RuntimeError(f"Expected 100% simulable val_cand_smiles, got {bad_n} unsimulable graph(s)")
    val_cand_graphs = [g for g in raw_val_graphs if g is not None]
    log(f"precomputed {len(val_cand_graphs):,} validation candidate graphs in {time.time() - t_vg:.1f} s")

    model, opt, init_info = build_model_and_opt(cfg, device, log)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    n_lib = data.n_library_train
    sampler = MoleculeSampler(
        data.rows[:n_lib],
        cfg.batch_size,
        rng,
        data.masses[:n_lib],
        data.synthetic[:n_lib],
        cfg.synthetic_cap,
        cfg.batch_mode,
        row_sampling=data.lib_row_sampling,
    )
    sim_sampler, rng_sim = None, None
    if data.n_train > n_lib:
        rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
        n_sim_epoch = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
        sim_sampler = SubsetSampler(
            data.rows[n_lib : data.n_train],
            cfg.batch_size,
            rng_sim,
            data.masses[n_lib : data.n_train],
            n_sim_epoch,
            cfg.batch_mode,
            row_sampling=data.sim_row_sampling,
        )
        log(
            f"epoch: {sampler.n_epoch:,} real ({sampler.batches_per_epoch()} batches) + "
            f"{sim_sampler.n_epoch:,} sim ({sim_sampler.batches_per_epoch()} batches)"
        )
    else:
        log(f"epoch: {sampler.n_epoch:,} real ({sampler.batches_per_epoch()} batches)")

    steps_per_epoch = min(
        sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0),
        cfg.max_steps_per_epoch or 10**9,
    )
    total_steps = steps_per_epoch * cfg.epochs
    curr_start = (
        int(round(total_steps * (1.0 - cfg.curriculum_final_share)))
        if (cfg.hard_negatives and data.exact_sampler is not None)
        else None
    )
    if cfg.warmup_epochs > 0:
        head_warmup = cfg.warmup_epochs * steps_per_epoch
    elif cfg.head_warmup_steps > 0:
        head_warmup = min(cfg.head_warmup_steps, max(1, steps_per_epoch // 2))
    else:
        head_warmup = 0
    log(
        f"schedule: {steps_per_epoch} steps/epoch x {cfg.epochs} = {total_steps} total steps; "
        f"head_warmup={head_warmup}, backbone_warmup={cfg.backbone_warmup_steps}, curriculum_start={curr_start}"
    )

    record: dict[str, Any] = {
        "run": cfg.run_name,
        "config": asdict(cfg),
        "init": init_info,
        "leakage_audit": data.leakage_audit,
        "runtime_leakage": 0,
        "hardware": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu": gpu_stats(),
            "cpu_count": os.cpu_count(),
        },
        "schedule": {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "head_warmup_steps": head_warmup,
            "backbone_warmup_steps": cfg.backbone_warmup_steps,
            "curriculum_start_step": curr_start,
        },
        "step0_val": None,
        "epochs": [],
        "best": None,
        "best_ema": None,
    }

    start_epoch = 0
    step = 0
    best_mrr = -1.0
    best_epoch = 0
    best_ema_mrr = -1.0
    best_ema_epoch = 0
    resumed = False

    resume_path: Path | None = None
    if cfg.resume:
        cand_r = (out_dir / "resume_state.pt") if cfg.resume == "auto" else Path(cfg.resume)
        if cand_r.is_file():
            resume_path = cand_r
        elif cfg.resume != "auto":
            raise FileNotFoundError(f"--resume checkpoint does not exist: {cand_r}")

    if resume_path is not None:
        log(f"Resuming full training state from {resume_path}...")
        # resume_state.pt holds numpy RNG bit_generator state dicts (trusted local trainer state)
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model_state_dict"], strict=True)
        model.to(device)
        opt.load_state_dict(rs["optimizer_state_dict"])
        if ema is not None and rs.get("ema_shadow") is not None:
            saved_keys = set(rs["ema_shadow"].keys())
            expected_keys = set(ema.shadow.keys())
            if saved_keys != expected_keys:
                missing_k = sorted(expected_keys - saved_keys)
                extra_k = sorted(saved_keys - expected_keys)
                raise RuntimeError(
                    f"--resume ema_shadow key mismatch: missing={missing_k[:5]} ({len(missing_k)}), "
                    f"unexpected={extra_k[:5]} ({len(extra_k)})"
                )
            for k, v in rs["ema_shadow"].items():
                ema.shadow[k].copy_(v.to(device=ema.shadow[k].device, dtype=ema.shadow[k].dtype))
            ema.num_updates = int(rs.get("ema_num_updates", 0))
        if rs.get("torch_rng_state") is not None:
            torch.set_rng_state(rs["torch_rng_state"])
        if device.type == "cuda" and rs.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(rs["cuda_rng_state"])
        if rs.get("numpy_rng_state") is not None:
            rng.bit_generator.state = rs["numpy_rng_state"]
        if rng_sim is not None and rs.get("numpy_rng_sim_state") is not None:
            rng_sim.bit_generator.state = rs["numpy_rng_sim_state"]
        start_epoch = int(rs["epoch"])
        step = int(rs["step"])
        best_mrr = float(rs["best_mrr"])
        best_epoch = int(rs["best_epoch"])
        best_ema_mrr = float(rs["best_ema_mrr"])
        best_ema_epoch = int(rs["best_ema_epoch"])
        if isinstance(rs.get("record"), dict):
            record = rs["record"]
        resumed = True
        log(
            f"Resumed cleanly at epoch {start_epoch}/{cfg.epochs}, step={step}, "
            f"best_mrr={best_mrr:.4f} (ep {best_epoch}), best_ema_mrr={best_ema_mrr:.4f} (ep {best_ema_epoch})"
        )
    else:
        metrics_jsonl.write_text("")
        # Step-0 baseline validation -> guarantees best.pt and best_ema.pt are >= step 0!
        t_v0 = time.monotonic()
        val0 = validate(
            model, data, val_cand_graphs, device,
            max_spectra_per_mol=cfg.val_max_spectra_per_mol,
            adduct_weights_preset=cfg.val_adduct_weights,
        )
        v0_s = time.monotonic() - t_v0
        rest0 = float(val0["combined"]["rest"]["mrr@25"])
        sc0 = model.scorer.scalar_values()
        record["step0_val"] = {"val": val0, "val_s": round(v0_s, 1), "scalars": sc0}
        best_mrr = rest0
        best_epoch = 0
        best_ema_mrr = rest0
        best_ema_epoch = 0
        model.save(out_dir / "best.pt", asdict(cfg), {"epoch": 0, "step": 0, "val": val0, "scalars": sc0})
        if ema is not None:
            ema.save(out_dir / "best_ema.pt", model, asdict(cfg), {"epoch": 0, "step": 0, "val": val0, "scalars": sc0})
        log(
            f"STEP 0 BASELINE VAL ({v0_s:.1f}s, {data.val_source}): rest MRR@25 combined={rest0:.4f}, "
            f"maxsim={val0['maxsim']['rest']['mrr@25']:.4f}, global={val0['global']['rest']['mrr@25']:.4f} "
            f"(initialized best.pt / best_ema.pt >= step 0!)"
        )
        _write_jsonl({"event": "step0_val", "epoch": 0, "step": 0, "rest_mrr25": rest0, "val": val0})

    backbones_unfrozen = (head_warmup == 0) or (step >= head_warmup)
    if not backbones_unfrozen:
        model.spec_encoder.set_backbone_trainable(False)
        model.mol_encoder.set_backbone_trainable(False)
        log(f"head warmup active until step {head_warmup} (DreaMS + Graphormer backbones frozen)")
    else:
        model.spec_encoder.set_backbone_trainable(True)
        model.mol_encoder.set_backbone_trainable(True)

    target_aid_vec = torch.tensor([ADDUCT_VOCAB.index(a) for a in TARGET_10_ADDUCTS], dtype=torch.long, device=device).unsqueeze(1)
    featurizer = ParallelGraphFeaturizer(workers=cfg.workers, cache_size_per_worker=cfg.worker_cache_size)
    featurizer.start()
    stopped_early_wall = False
    last_completed_epoch = start_epoch

    try:
        for epoch in range(start_epoch, cfg.epochs):
            t_ep = time.monotonic()
            model.train()
            if not backbones_unfrozen:
                model.spec_encoder.backbone.eval()
                model.mol_encoder.graphormer.eval()

            raw_iter = epoch_batches(sampler, sim_sampler, n_lib)
            pending: collections.deque = collections.deque()
            epoch_start_step = step
            submitted = 0

            def _enqueue() -> bool:
                nonlocal submitted
                if submitted >= steps_per_epoch:
                    return False
                item = next(raw_iter, None)
                if item is None:
                    return False
                mols, rows, is_sim = item
                st_idx = epoch_start_step + submitted
                step_rng = rng_sim if is_sim else rng
                raw_aids = torch.from_numpy(data.store.adduct[np.asarray(rows, dtype=np.int64)].copy())
                sb = data.store.batch(rows, cfg.condition_dropout, step_rng, cfg.energy_dropout)
                pos_smis = [data.smiles[int(m)] for m in mols]
                neg_smis: list[str] = []
                active_curr = curr_start is not None and st_idx >= curr_start and data.exact_sampler is not None
                if active_curr:
                    ex14 = {data.molecules[int(m)][:14] for m in mols}
                    ex14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols if data.exact_sampler.mol_ik14[int(m)]}
                    neg_smis = data.exact_sampler.sample_smiles(
                        mols,
                        cfg.k_negatives,
                        cfg.exact_pubchem_share,
                        0.0 if is_sim else cfg.negative_library_share,
                        step_rng,
                        ex14,
                        max_total_neg=cfg.max_neg_per_batch,
                    )
                fut = featurizer.submit(pos_smis, pos_canonicalized=True, neg_smiles=neg_smis)
                pending.append((is_sim, active_curr, sb, raw_aids, fut, len(neg_smis)))
                submitted += 1
                return True

            for _ in range(min(cfg.prefetch_depth, steps_per_epoch)):
                if not _enqueue():
                    break

            losses_main: list[float] = []
            losses_ms: list[float] = []
            losses_sim: list[float] = []
            adduct_loss_sum = torch.zeros(len(TARGET_10_ADDUCTS), dtype=torch.float64, device=device)
            adduct_loss_cnt = torch.zeros(len(TARGET_10_ADDUCTS), dtype=torch.float64, device=device)
            n_neg_epoch = 0
            b_idx = 0

            while pending:
                is_sim, active_curr, sb_cpu, raw_aids_cpu, fut, n_neg_s = pending.popleft()
                _enqueue()

                if not backbones_unfrozen and step >= head_warmup:
                    backbones_unfrozen = True
                    model.spec_encoder.set_backbone_trainable(True)
                    model.mol_encoder.set_backbone_trainable(True)
                    model.train()
                    log(f"step {step}: head warmup complete -> unfroze DreaMS + Graphormer backbones!")

                b_mult, h_mult = lr_schedule_mult(
                    step, total_steps, head_warmup, cfg.backbone_warmup_steps,
                    curr_start, cfg.curriculum_lr_restart, cfg.curriculum_warmup_steps,
                )
                for g in opt.param_groups:
                    gn = g["name"]
                    if gn.startswith("dreams"):
                        g["lr"] = cfg.lr_dreams * b_mult
                    elif gn.startswith("fourier_ext"):
                        g["lr"] = cfg.lr_fourier_ext * b_mult
                    elif gn.startswith("graphormer"):
                        g["lr"] = cfg.lr_graphormer * b_mult
                    else:
                        g["lr"] = cfg.lr_heads * h_mult

                pos_gb_cpu, neg_gb_cpu = featurizer.resolve(fut, pin_memory=(device.type == "cuda"))
                if device.type == "cuda":
                    sb_cpu = pin_spec_batch(sb_cpu)
                    raw_aids_cpu = raw_aids_cpu.pin_memory()
                sb = move_spec_batch(sb_cpu, device, non_blocking=(device.type == "cuda"))
                raw_aids = raw_aids_cpu.to(device, non_blocking=(device.type == "cuda"))
                pos_gb = move_graph_batch(pos_gb_cpu, device, non_blocking=(device.type == "cuda"))
                neg_gb = move_graph_batch(neg_gb_cpu, device, non_blocking=(device.type == "cuda")) if neg_gb_cpu is not None else None
                n_neg_epoch += n_neg_s

                with model.autocast(device):
                    so = model.encode_spectra(sb)
                    mo = model.encode_molecules(pos_gb)
                    nmo = model.encode_molecules(neg_gb) if neg_gb is not None else None

                # Strict FP32 similarity / temperature / InfoNCE loss!
                with torch.autocast(device_type=device.type, enabled=False):
                    loss, linfo = model.contrastive_loss(
                        so, mo, nmo, aux_maxsim_weight=cfg.aux_maxsim_weight, return_per_sample=True
                    )
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite loss detected at epoch {epoch + 1}, step {step}")

                # Vectorized per-adduct loss tracking on device across all 10 competition adducts
                ad_mask = (raw_aids.unsqueeze(0) == target_aid_vec).to(torch.float64)
                per_s_f64 = linfo["per_sample_s2m"].to(torch.float64)
                adduct_loss_sum.add_(ad_mask @ per_s_f64)
                adduct_loss_cnt.add_(ad_mask.sum(dim=1))

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                        cfg.grad_clip,
                    )
                opt.step()
                if ema is not None:
                    ema.update(model)

                losses_main.append(linfo["loss_main"])
                losses_ms.append(linfo["loss_maxsim"])
                if is_sim:
                    losses_sim.append(linfo["loss_main"])
                step += 1
                b_idx += 1

                if cfg.log_every and (b_idx % cfg.log_every == 0 or b_idx == steps_per_epoch):
                    sc = model.scorer.scalar_values()
                    log(
                        f"ep {epoch + 1}/{cfg.epochs} step {b_idx}/{steps_per_epoch} (tot {step}/{total_steps}) "
                        f"loss={np.mean(losses_main[-cfg.log_every:]):.4f} ms_loss={np.mean(losses_ms[-cfg.log_every:]):.4f} "
                        f"lr_b={b_mult:.3f} lr_h={h_mult:.3f} a={sc['alpha']:.3f} g={sc['gamma']:.3f} s={sc['scale']:.1f} "
                        f"{'CURR ' if active_curr else ''}({(time.monotonic() - t_ep) / b_idx:.3f} s/step)"
                    )

            train_s = time.monotonic() - t_ep
            t_val = time.monotonic()
            val = validate(
                model, data, val_cand_graphs, device,
                max_spectra_per_mol=cfg.val_max_spectra_per_mol,
                adduct_weights_preset=cfg.val_adduct_weights,
            )
            val_ema = None
            if ema is not None:
                with ema.apply_to(model):
                    val_ema = validate(
                        model, data, val_cand_graphs, device,
                        max_spectra_per_mol=cfg.val_max_spectra_per_mol,
                        adduct_weights_preset=cfg.val_adduct_weights,
                    )
            val_s = time.monotonic() - t_val

            rest_comb = float(val["combined"]["rest"]["mrr@25"])
            rest_ms = float(val["maxsim"]["rest"]["mrr@25"])
            rest_glb = float(val["global"]["rest"]["mrr@25"])
            sc = model.scorer.scalar_values()

            ad_sum_cpu = adduct_loss_sum.detach().cpu().tolist()
            ad_cnt_cpu = adduct_loss_cnt.detach().cpu().tolist()
            loss_by_adduct_10 = {
                a: {"loss": (round(float(s / c), 4) if c > 0 else None), "n": int(round(c))}
                for a, s, c in zip(TARGET_10_ADDUCTS, ad_sum_cpu, ad_cnt_cpu)
            }

            entry: dict[str, Any] = {
                "epoch": epoch + 1,
                "steps": step,
                "loss_main": round(float(np.mean(losses_main)), 4) if losses_main else None,
                "loss_maxsim": round(float(np.mean(losses_ms)), 4) if losses_ms else None,
                "loss_sim": round(float(np.mean(losses_sim)), 4) if losses_sim else None,
                "loss_by_adduct_10": loss_by_adduct_10,
                "negatives_used": int(n_neg_epoch),
                "scalars": sc,
                "train_s": round(train_s, 1),
                "val_s": round(val_s, 1),
                "val": val,
                **({"val_ema": val_ema} if val_ema is not None else {}),
            }
            record["epochs"].append(entry)
            ema_str = (
                f" | val_ema rest={val_ema['combined']['rest']['mrr@25']:.4f} "
                f"(ms={val_ema['maxsim']['rest']['mrr@25']:.4f})"
                if val_ema is not None
                else ""
            )
            log(
                f"EPOCH {epoch + 1}/{cfg.epochs}: loss={entry['loss_main']:.4f} | "
                f"val MRR@25 rest={rest_comb:.4f} (ms={rest_ms:.4f}, glb={rest_glb:.4f}){ema_str} | "
                f"a={sc['alpha']:.3f} g={sc['gamma']:.3f} s={sc['scale']:.1f} | {train_s:.0f}s train, {val_s:.0f}s val"
            )
            _write_jsonl({"event": "epoch", **entry})

            # Atomic checkpoint saves!
            model.save(out_dir / "last.pt", asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val, "scalars": sc})
            if rest_comb > best_mrr:
                best_mrr = rest_comb
                best_epoch = epoch + 1
                model.save(out_dir / "best.pt", asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val, "scalars": sc})

            if ema is not None:
                ema.save(out_dir / "ema.pt", model, asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val_ema, "scalars": val_ema["scalars"]})
                ema_rest = float(val_ema["combined"]["rest"]["mrr@25"])
                if ema_rest > best_ema_mrr:
                    best_ema_mrr = ema_rest
                    best_ema_epoch = epoch + 1
                    ema.save(
                        out_dir / "best_ema.pt", model, asdict(cfg),
                        {"epoch": epoch + 1, "step": step, "val": val_ema, "scalars": val_ema["scalars"]},
                    )

            last_completed_epoch = epoch + 1
            record["best"] = {"epoch": best_epoch, "rest_mrr25_combined": best_mrr}
            if ema is not None:
                record["best_ema"] = {"epoch": best_ema_epoch, "rest_mrr25_combined": best_ema_mrr}
            record["elapsed_s"] = round(time.monotonic() - t_run0, 1)
            _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
            _save_resume_state(
                out_dir / "resume_state.pt",
                epoch=last_completed_epoch,
                step=step,
                best_mrr=best_mrr,
                best_epoch=best_epoch,
                best_ema_mrr=best_ema_mrr,
                best_ema_epoch=best_ema_epoch,
                model=model,
                opt=opt,
                ema=ema,
                rng=rng,
                rng_sim=rng_sim,
                record=record,
            )

            if cfg.max_wall_seconds > 0 and (time.monotonic() - t_run0) >= cfg.max_wall_seconds:
                stopped_early_wall = True
                log(f"Reached soft wall-clock cap ({cfg.max_wall_seconds:.0f}s) cleanly after epoch {epoch + 1}; stopping.")
                break
    finally:
        featurizer.close()

    # Post-loop save guarantee (ensures last.pt, ema.pt, resume_state.pt, and JSON record are always fresh!)
    sc_fin = model.scorer.scalar_values()
    if not (out_dir / "last.pt").is_file() or stopped_early_wall or resumed:
        model.save(out_dir / "last.pt", asdict(cfg), {"epoch": last_completed_epoch, "step": step, "scalars": sc_fin})
    if ema is not None and (not (out_dir / "ema.pt").is_file() or stopped_early_wall or resumed):
        with ema.apply_to(model):
            sc_ema_fin = model.scorer.scalar_values()
        ema.save(out_dir / "ema.pt", model, asdict(cfg), {"epoch": last_completed_epoch, "step": step, "scalars": sc_ema_fin})
    record["stopped_early_wall"] = stopped_early_wall
    record["elapsed_s"] = round(time.monotonic() - t_run0, 1)
    _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
    _save_resume_state(
        out_dir / "resume_state.pt",
        epoch=last_completed_epoch,
        step=step,
        best_mrr=best_mrr,
        best_epoch=best_epoch,
        best_ema_mrr=best_ema_mrr,
        best_ema_epoch=best_ema_epoch,
        model=model,
        opt=opt,
        ema=ema,
        rng=rng,
        rng_sim=rng_sim,
        record=record,
    )
    log(
        f"TRAINING DONE: best ep {best_epoch} rest MRR@25={best_mrr:.4f}"
        + (f", best_ema ep {best_ema_epoch} rest MRR@25={best_ema_mrr:.4f}" if ema is not None else "")
        + f" in {record['elapsed_s']:.1f}s"
    )
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave C2 (FLARE v2) Upgraded Bidirectional Peak-to-Atom MaxSim Trainer")
    ap.add_argument("--benchmark", action="store_true", help="Run GPU throughput & VRAM benchmark instead of training")
    ap.add_argument("--bench-batches", default="256,512", help="Comma-separated batch sizes for --benchmark")
    ap.add_argument("--bench-steps", type=int, default=50)
    ap.add_argument("--run-name", default="flare_v2")
    ap.add_argument("--ranker-init", default=DEFAULT_RANKER_INIT)
    ap.add_argument("--glacier-init", default=DEFAULT_GLACIER_INIT)
    ap.add_argument("--glacier-source", default="inten_root_module")
    ap.add_argument("--library", required=True)
    ap.add_argument("--pool-a", default="")
    ap.add_argument("--library-keys", default="")
    ap.add_argument("--banned-keys", required=True)
    ap.add_argument("--sim-exclude-keys", default="")
    ap.add_argument("--simulated-manifest", default="")
    ap.add_argument("--simulated-molecules", default="")
    ap.add_argument("--library-adduct-weights", default="balanced_target")
    ap.add_argument("--simulated-adduct-weights", default="pos_mh:50,neg_mh:35,neg_formate:15")
    ap.add_argument("--exact-formula-negatives", default="")
    ap.add_argument("--train-molecule-formulas", default="")
    ap.add_argument("--val-exact-formula-panel", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--d-int", type=int, default=128)
    ap.add_argument("--simulated-cap", type=float, default=0.6666667)
    ap.add_argument("--condition-dropout", type=float, default=0.0)
    ap.add_argument("--energy-dropout", type=float, default=0.50)
    ap.add_argument("--hard-negatives", type=int, default=1)
    ap.add_argument("--k-negatives", type=int, default=3)
    ap.add_argument("--max-neg-per-batch", type=int, default=512)
    ap.add_argument("--curriculum-final-share", type=float, default=0.35)
    ap.add_argument("--curriculum-lr-restart", type=float, default=0.35)
    ap.add_argument("--curriculum-warmup-steps", type=int, default=150)
    ap.add_argument("--lr-dreams", type=float, default=3e-5)
    ap.add_argument("--lr-fourier-ext", type=float, default=6e-5)
    ap.add_argument("--lr-graphormer", type=float, default=6e-5)
    ap.add_argument("--lr-heads", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--aux-maxsim-weight", type=float, default=0.20)
    ap.add_argument("--warmup-epochs", type=int, default=0)
    ap.add_argument("--head-warmup-steps", type=int, default=250)
    ap.add_argument("--backbone-warmup-steps", type=int, default=300)
    ap.add_argument("--n-val-molecules", type=int, default=3000)
    ap.add_argument("--val-eval-rest-cap", type=int, default=1000)
    ap.add_argument("--val-eval-syn-cap", type=int, default=200)
    ap.add_argument("--val-max-spectra-per-mol", type=int, default=12)
    ap.add_argument("--val-adduct-weights", default="formate_equal")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worker-cache-size", type=int, default=80000)
    ap.add_argument("--prefetch-depth", type=int, default=8)
    ap.add_argument("--compile-dreams", type=int, default=1)
    ap.add_argument("--compile-graphormer", type=int, default=0)
    ap.add_argument("--n-train-molecules", type=int, default=None)
    ap.add_argument("--n-simulated-molecules", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--tiny-model-test", action="store_true", help="CPU unit/smoke test tiny architecture")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = TrainConfig(
        run_name=a.run_name,
        ranker_init=a.ranker_init,
        glacier_init=a.glacier_init,
        glacier_source=a.glacier_source,
        library=a.library,
        pool_a=a.pool_a,
        library_keys=a.library_keys,
        banned_keys=a.banned_keys,
        sim_exclude_keys=a.sim_exclude_keys,
        simulated_manifest=a.simulated_manifest,
        simulated_molecules=a.simulated_molecules,
        library_adduct_weights=a.library_adduct_weights,
        simulated_adduct_weights=a.simulated_adduct_weights,
        exact_formula_negatives=a.exact_formula_negatives,
        train_molecule_formulas=a.train_molecule_formulas,
        val_exact_formula_panel=a.val_exact_formula_panel,
        out_dir=a.out_dir,
        d_int=a.d_int,
        epochs=a.epochs,
        batch_size=a.batch_size,
        simulated_cap=a.simulated_cap,
        condition_dropout=a.condition_dropout,
        energy_dropout=a.energy_dropout,
        hard_negatives=bool(a.hard_negatives),
        k_negatives=a.k_negatives,
        max_neg_per_batch=a.max_neg_per_batch,
        curriculum_final_share=a.curriculum_final_share,
        curriculum_lr_restart=a.curriculum_lr_restart,
        curriculum_warmup_steps=a.curriculum_warmup_steps,
        lr_dreams=a.lr_dreams,
        lr_fourier_ext=a.lr_fourier_ext,
        lr_graphormer=a.lr_graphormer,
        lr_heads=a.lr_heads,
        weight_decay=a.weight_decay,
        ema_decay=a.ema_decay,
        aux_maxsim_weight=a.aux_maxsim_weight,
        warmup_epochs=a.warmup_epochs,
        head_warmup_steps=a.head_warmup_steps,
        backbone_warmup_steps=a.backbone_warmup_steps,
        n_val_molecules=a.n_val_molecules,
        val_eval_rest_cap=a.val_eval_rest_cap,
        val_eval_syn_cap=a.val_eval_syn_cap,
        val_max_spectra_per_mol=a.val_max_spectra_per_mol,
        val_adduct_weights=a.val_adduct_weights,
        workers=a.workers,
        worker_cache_size=a.worker_cache_size,
        prefetch_depth=a.prefetch_depth,
        compile_dreams=bool(a.compile_dreams),
        compile_graphormer=bool(a.compile_graphormer),
        n_train_molecules=a.n_train_molecules,
        n_simulated_molecules=a.n_simulated_molecules,
        max_steps_per_epoch=a.max_steps_per_epoch,
        max_wall_seconds=a.max_wall_seconds,
        resume=a.resume,
        device=a.device,
        seed=a.seed,
        log_every=a.log_every,
        tiny_model_test=bool(a.tiny_model_test),
    )
    if a.benchmark:
        bss = [int(x.strip()) for x in a.bench_batches.split(",") if x.strip()]
        run_benchmark(cfg, bss, bench_steps=a.bench_steps)
    else:
        train(cfg)


if __name__ == "__main__":
    main()
