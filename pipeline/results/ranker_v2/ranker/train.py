"""Train the class-2 ranker: presets E0..E4 (docs/rankers/class2_ranker_plan.md, "Training"), the molecule-first loop with
symmetric InfoNCE, the isomer curriculum, per-epoch validation on held-out molecules, checkpoints and run records.

  .venv/bin/python -I ranker/train.py --preset E0 [--smoke] [--device cpu|cuda|mps] [--run-name NAME] [--epochs N]
      [--batch-size B] [--set key=value ...]

Presets (one thing changes at a time; the regime is `frozen`, `lower_frozen` or `all`):
  E0   fingerprint encoder, batch negatives only, backbone frozen        E0b  as E0, lower_frozen      E0c  as E0, all
  E1   the chosen regime (default `all` until E0b/E0c decide), batch negatives only
  E2   E1 plus the isomer curriculum (K = 16 pool-window negatives per positive in the final 10 % of steps)
  E3   E2 with the graph encoder (a stub that raises; the next pull request)
  E4   E2's configuration with the spectrum encoder trained from scratch: the same epochs, batch and steps (matched
       compute), the backbone in its own optimiser group at `lr_scratch` (1e-4, DreaMS's pretraining rate) under a
       linear warm-up of `scratch_warmup_steps` (5,000 as DreaMS's, clamped to a tenth of the run)
  E6   E2 with the positive-only training molecules subsampled (`match_polarity_molecules`) so that the molecules with
       positive-mode spectra equal in number the molecules with negative-mode spectra: the training imbalance between
       the polarities removed, everything else as E2 (docs/rankers/class2_ranker.md, decision C)

`--smoke`: 2,000 training molecules, 200 validation molecules, 2 epochs, batch 32, CPU; the acceptance test of the
loop (minutes on the laptop). Checkpoints go to build/ranker/checkpoints/<run>/, the run record (config, the
validation curve per epoch, timings, hardware) to results/ranker/<run>.json. The validation is a mini-retrieval:
each held-out molecule's tier-A window ranked by cosine over one sampled spectrum, MRR@25 and hit@1, overall and per
source group (`enveda180`: molecules whose library spectra all come from the synthetic screening library; `rest`:
every other molecule). Early stopping and best.pt follow the `rest` group, the one that looks like the hidden test;
an epoch samples every `rest` training molecule and at most `synthetic_cap` of enveda-180 ones, and cuts its batches
by `batch_mode` (`mixed` by default: mass-sorted batches of near-isobars alternating with random ones, so the
in-batch negatives are not separable by mass alone) (data.MoleculeSampler).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import platform
import queue
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))  # `ranker` (and `/content/work/clean` on Colab)
if len(_THIS.parents) >= 5 and (_THIS.parents[4] / "clean").is_dir():
    sys.path.insert(0, str(_THIS.parents[4]))  # repo root for `clean/` and `pipeline/`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ranker import CHECKPOINTS, DREAMS_CHECKPOINT, EXCLUDE_KEYS, FINGERPRINTS, LIBRARY, POOL, RESULTS  # noqa: E402
from ranker.data import (  # noqa: E402
    ADDUCT_VOCAB,
    INTENSITY_TRANSFORMS,
    FormulaGroupSampler,
    MoleculeSampler,
    SpectrumStore,
    SubsetSampler,
    adduct_polarity,
    build_row_sampling_cdfs,
    exclude_keys,
    interleave,
    library_key_sets,
    load_simulated,
    load_spectra,
    molecule_polarities,
    molecule_split,
    near_duplicate_mask,
    parse_library_adduct_weights,
    parse_simulated_adduct_weights,
    read_molecule_table,
    resolve_simulated_sources,
)
from ranker.dreams_layers import ScaleNorm  # noqa: E402
from ranker.loss import info_nce  # noqa: E402
from ranker.model import PairModel, amp_enabled, apply_regime, build_model, cosine_decay, curriculum_restart, linear_warmup  # noqa: E402
from ranker.negatives import Curriculum, ExactFormulaSampler, PoolArrays, TierBFingerprints, TierBSampler, Windows, draw_negatives, load_pool, negative_exclusions  # noqa: E402
from ranker.structures import FP_BITS, FingerprintSet, ensure_fingerprints  # noqa: E402

VAL_MODES = ("deterministic_pooled", "legacy_single")
SELECTION_SOURCES = ("pool_a", "exact_formula_panel")
TRACKED_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
EXTENDED_ADDUCTS = (
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+K]+",
    "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Cl]-", "[M-H2O-H]-",
)
OBSERVABILITY_MODULES = ("dreams", "fourier_ext", "fp_encoder", "cond_tokens", "temperature")
_NO_DECAY_MODULE_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.Embedding,
    ScaleNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


def _json_safe(obj):
    """Recursively convert numpy/Path values and replace non-finite floats (NaN/Inf) with None for valid RFC 8259 JSON."""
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


def _safe_bool_array(col: pa.ChunkedArray) -> np.ndarray:
    """Convert a nullable Arrow boolean/numeric column to a numpy bool array (null/NaN -> False)."""
    if pa.types.is_boolean(col.type):
        return pc.fill_null(col, False).to_numpy(zero_copy_only=False).astype(bool)
    if pa.types.is_integer(col.type):
        return pc.not_equal(pc.fill_null(col, 0), 0).to_numpy(zero_copy_only=False).astype(bool)
    arr = col.to_numpy(zero_copy_only=False)
    out = np.zeros(len(arr), dtype=bool)
    for i, v in enumerate(arr.tolist()):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        out[i] = bool(v)
    return out


def _safe_int_fk(val) -> int:
    """Parse a nullable/float formula_key value to non-negative int (0 on null/NaN/non-positive)."""
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return 0
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return 0
    return iv if iv > 0 else 0


@dataclass
class Config:
    preset: str = "E0"
    run_name: str = ""
    regime: str = "frozen"  # frozen | lower_frozen | all
    structure_encoder: str = "fingerprint"  # fingerprint | graph (E3, not implemented)
    backbone_init: str = "dreams"  # dreams | scratch (E4)
    condition_mode: str = "additive"  # additive (exact at step 0; the default since 28 Oct 2026) | tokens (attended like peaks; an experiment)
    use_instrument_token: bool = False  # off: in the library "timsTOF" names enveda-180, not the instrument (docs/rankers/class2_ranker.md, 28 Oct 2026)
    fourier_periods: list = field(default_factory=lambda: [2000.0, 4000.0])
    hard_negatives: bool = False
    k_negatives: int = 16
    negative_library_share: float = 0.5  # of the K: drawn from the window's library molecules; the rest from its other molecules
    negative_pool_tiers: str = "A"  # the pool tiers the hard negatives come from: "A" (every run before final30B) or "AB" (docs/rankers/ranker_tierb_negatives.md)
    negative_tier_b_share: float = 0.0  # with "AB": round(K x share) of the K from the window's tier-B rows; the rest (and any a window lacks) from tier A
    negative_tier_b_processes: int = 12  # the workers fingerprinting the drawn tier-B rows on the fly
    curriculum_final_share: float = 0.1
    curriculum_lr_restart: float = 0.3  # the learning-rate schedule restarts at this share of the peak when the curriculum starts
    curriculum_warmup_steps: int = 200  # linear warm-up to the restart value (clamped to half the curriculum's steps), then cosine to the end
    batch_size: int = 256
    synthetic_cap: float = 0.3  # enveda-180 molecules are at most this share of an epoch (68 % of the training molecules otherwise)
    match_polarity_molecules: bool = False  # E6: a seeded random subset of the positive-only training molecules is dropped so that the molecules with positive spectra equal those with negative spectra
    batch_mode: str = "mixed"  # random | mass (batches of near-isobars, so the in-batch negatives are not separable by mass) | mixed (alternating)
    lr_pretrained: float = 1e-5
    lr_new: float = 1e-3
    lr_fourier_ext: float = 1e-4  # bounded LR for FourierExtension.proj (stops 14.3x blowup over pretrained ff_fourier)
    lr_scratch: float = 1e-4  # a backbone trained from scratch (E4): DreaMS's own pretraining rate, in its own group under a linear warm-up
    scratch_warmup_steps: int = 5000  # DreaMS pretrained with 5,000 linear warm-up steps at batch 256; clamped to SCRATCH_WARMUP_MAX_SHARE of the run
    lr_warmup_epochs: float = 0.5  # linear LR warm-up at step 0 (epochs; overridden by lr_warmup_steps when set)
    lr_warmup_steps: int | None = None  # explicit step-0 linear LR warm-up steps (None -> round(lr_warmup_epochs * steps_per_epoch))
    unfreeze_warmup_epochs: float = 1.0  # linear LR warm-up strictly on pretrained_* when the DreaMS backbone unfreezes
    unfreeze_warmup_steps: int | None = None  # explicit unfreeze warm-up steps on pretrained_* (None -> round(unfreeze_warmup_epochs * steps_per_epoch))
    weight_decay: float = 0.01
    warmup_epochs: int = 1  # frozen-backbone head warm-up epochs before the regime applies (none when the regime is frozen)
    epochs: int = 20
    patience: int = 3
    temperature: float = 0.05
    learn_temperature: bool = False
    # Default 0.0: with use_instrument_token=False, nonzero condition_dropout replaces adduct labels with `unknown`
    # on training spectra even though 0 / 26,839 evaluation spectra have an unknown adduct.
    condition_dropout: float = 0.0
    energy_dropout: float = 0.5  # the energy token: a known energy list on a timsTOF spectrum means enveda-180, so it is hidden half the time
    grad_clip: float = 1.0
    mixed_precision: bool = True  # bfloat16 autocast on CUDA for transformer & structure encoder (Fourier phases always FP32; ff_fourier optionally BF16 via ff_fourier_bf16)
    n_val_molecules: int = 3000
    n_train_molecules: int | None = None  # all when None
    val_mode: str = "deterministic_pooled"  # deterministic_pooled (multi-spectrum pooled, zero RNG) | legacy_single (opt-in reproduction)
    val_exact_formula_panel: str = ""  # optional exact-formula PubChem-inclusive validation candidate panel parquet
    selection_source: str = "pool_a"  # pool_a (default) | exact_formula_panel (select best.pt/best_ema.pt on exact-formula panel)
    ema_decay: float = 0.0  # optional Exponential Moving Average decay (e.g. 0.999; 0.0 = off); saves ema.pt with strict=True schema
    validate_ema: bool = False  # if True (with ema_decay > 0), run validate() on EMA weights every epoch and save best_ema.pt
    strict_exclude_14: bool = False  # if True, enforce full-key AND 14-char prefix exclusion across train/val/sim/negatives/panel
    library_adduct_weights: str = ""  # optional real-library within-molecule adduct weighting preset (e.g. "balanced_target") or spec
    track_extended_adducts: bool = False  # if True, log all 10 target adducts in obs["loss_by_adduct_extended"] & val["by_adduct_extended"]
    save_curriculum_epochs: bool = False  # preserve epoch_NNN.pt for every epoch with active curriculum steps
    keep_last_k: int = 0  # retain the last K epoch_NNN.pt checkpoints (0 = off; never deletes curriculum-protected epochs)
    pool_tiers: str = "A"
    ppm: float = 5.0
    seed: int = 0
    device: str = "auto"
    processes: int = 8
    smoke: bool = False
    max_steps_per_epoch: int | None = None  # tests only
    log_every: int = 20
    dreams_checkpoint: str = str(DREAMS_CHECKPOINT)
    library: str = str(LIBRARY)
    pool: str = str(POOL)
    exclude_keys: str = str(EXCLUDE_KEYS)
    fingerprints_dir: str = str(FINGERPRINTS)
    checkpoints_dir: str = str(CHECKPOINTS)
    results_dir: str = str(RESULTS)
    pool_cache_dir: str = ""  # default: the fingerprints' parent (build/ranker)
    backbone_args_override: dict | None = None  # the from-scratch backbone's architecture (tests use a tiny one)
    # simulated spectra: a single parquet, a comma-separated list of parquets, OR a factory_manifest.json (Exp 2a).
    simulated: str = ""  # parquet path, comma-separated paths, or manifest JSON
    simulated_molecules: str = ""  # optional explicit simulated_molecules.parquet (resolved automatically when empty)
    simulated_adduct_weights: str = ""  # optional per-adduct/source weights, e.g. "50:35:15" or "[M+H]+:50,[M-H]-:35,[M+CH2O2-H]-:15"
    simulated_cap: float = 0.5  # the simulated molecules' share of an epoch's molecules: cap / (1 - cap) times the library's
    simulated_exclude: str = ""  # a file of molecule keys left out of the simulated molecules (one per line)
    n_simulated_molecules: int | None = None  # the first N admitted simulated molecules only (smoke runs and tests)
    # isomer batches (pipeline/docs/isomer-synthetic-data.md on main, run B): 0 cuts the simulated batches as the
    # library's are (batch_mode); N > 0 draws the near-isobar half of each epoch's simulated molecules as formula groups
    # of at most N (data.FormulaGroupSampler; the molecule table needs formula_key and source)
    simulated_groups: int = 0
    # a table (key_a, key_b) of simulated molecules whose simulated spectra are nearly the same: within a batch neither
    # is counted as the other's negative (loss.info_nce, `ignore`). "" for none
    simulated_near_duplicates: str = ""
    # Experiment 2b upgrades (both opt-in, default preserves exact baseline behavior):
    intensity_transform: str = "linear"  # linear | sqrt (applied to peak rows 1..N_PEAKS; precursor row 0 stays 1.1)
    exact_formula_negatives: str = ""  # path to exact_formula_negatives.parquet ("" for off)
    train_molecule_formulas: str = ""  # path to train_molecule_formulas.parquet (default: beside exact_formula_negatives)
    exact_pubchem_share: float = 0.5  # share of K drawn from exact-formula PubChem-only isomers
    # Ranker-v2 L4 fast-path optimizations (numerically verified 0.999977 cos vs strict FP32; granular flags default to fast_path when None):
    fast_path: bool = True
    use_tf32: bool | None = None  # TF32 matmul/cudnn on CUDA (default: fast_path on CUDA)
    sparse_front_end: bool | None = None  # compute fourier_enc + ff_fourier.ff[0] + fourier_ext only on active non-pad tokens + 1 zero
    sparse_ff_tail: bool = False  # if True, also run ff_fourier.ff[1:] only on active + 1 zero token
    ff_fourier_bf16: bool | None = None  # default: fast_path on CUDA (verified 0.999977 cos vs strict fp32 on ssl_model.ckpt!)
    use_sdpa: bool | None = None  # fused F.scaled_dot_product_attention preserving exact (B, 1, N, 1) query-mask semantics
    sdpa_align_bias: bool = False  # optional pad to multiple of 8 (not needed on PyTorch 2.14 mem_efficient; off saves ~4.6 ms/step)
    fused_adamw: bool | None = None  # AdamW(..., fused=True) on CUDA
    compile_model: bool | None = None  # torch.compile(transformer_encoder & structure_encoder, dynamic=True) on CUDA
    prefetch_batches: bool | None = None  # 1-thread background Prefetcher + pinned memory + non_blocking H2D
    defer_loss_sync: bool | None = None  # accumulate loss.detach() on GPU, sync only every log_every steps
    fast_data: bool | None = None  # vectorized SpectrumStore.spectra + pre-indexed mol_fp_idx/pool_fp_idx

    def resolved_fast_options(self, device: torch.device) -> dict[str, bool]:
        """Resolve all granular fast-path toggles from `self.fast_path` and target `device`."""
        is_cuda = device.type == "cuda"
        fp = bool(self.fast_path)

        def _pick(val: bool | None, cuda_only: bool = False) -> bool:
            flag = fp if val is None else bool(val)
            return flag and is_cuda if cuda_only else flag

        return {
            "fast_path": fp,
            "use_tf32": _pick(self.use_tf32, cuda_only=True),
            "sparse_front_end": _pick(self.sparse_front_end),
            "sparse_ff_tail": bool(self.sparse_ff_tail),
            "ff_fourier_bf16": _pick(self.ff_fourier_bf16, cuda_only=True),
            "use_sdpa": _pick(self.use_sdpa),
            "sdpa_align_bias": bool(self.sdpa_align_bias and is_cuda),
            "fused_adamw": _pick(self.fused_adamw, cuda_only=True),
            "compile_model": (fp and is_cuda) if self.compile_model is None else bool(self.compile_model),
            "prefetch_batches": _pick(self.prefetch_batches),
            "defer_loss_sync": _pick(self.defer_loss_sync),
            "fast_data": _pick(self.fast_data),
        }

    def name(self) -> str:
        return self.run_name or (f"{self.preset}_smoke" if self.smoke else self.preset)

    def tier_b_negatives(self) -> int:
        """How many of the K come from tier B: round(K x negative_tier_b_share) with "AB", else 0. Raises on a
        combination that would silently do nothing (a share without tier B, tier B without a share or without the
        curriculum)."""
        if self.negative_pool_tiers not in ("A", "AB"):
            raise ValueError(f"negative_pool_tiers must be 'A' or 'AB', not {self.negative_pool_tiers!r}")
        if not 0.0 <= self.negative_tier_b_share <= 1.0:
            raise ValueError(f"negative_tier_b_share must lie in [0, 1], not {self.negative_tier_b_share}")
        with_b = self.negative_pool_tiers == "AB"
        if with_b != (self.negative_tier_b_share > 0):
            raise ValueError(f"negative_pool_tiers {self.negative_pool_tiers!r} with negative_tier_b_share {self.negative_tier_b_share}: "
                             "tier-B negatives need both 'AB' and a positive share")
        if with_b and not self.hard_negatives:
            raise ValueError("tier-B negatives need the curriculum (hard_negatives)")
        return int(round(self.k_negatives * self.negative_tier_b_share)) if with_b else 0


PRESETS = {
    "E0": {"regime": "frozen"},
    "E0b": {"regime": "lower_frozen"},
    "E0c": {"regime": "all"},
    "E1": {"regime": "all"},
    "E2": {"regime": "all", "hard_negatives": True},
}
PRESETS["E3"] = {**PRESETS["E2"], "structure_encoder": "graph"}
PRESETS["E4"] = {**PRESETS["E2"], "backbone_init": "scratch"}  # E2 at matched compute: the same epochs, batch and steps; only the initialisation differs
PRESETS["E6"] = {**PRESETS["E2"], "match_polarity_molecules": True}  # E2 with the polarity imbalance of the training molecules removed
SMOKE = {"n_train_molecules": 2000, "n_val_molecules": 200, "epochs": 2, "batch_size": 32, "device": "cpu", "processes": 4, "log_every": 10}
SCRATCH_WARMUP_MAX_SHARE = 0.1  # the from-scratch warm-up is at most this share of the run's steps (DreaMS's 5,000 were 7 % of its 71,500)


def make_config(preset: str, smoke: bool = False, **overrides) -> Config:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    values = {"preset": preset, **PRESETS[preset]}
    if smoke:
        values.update(SMOKE, smoke=True)
    values.update(overrides)
    return Config(**values)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hardware(device: torch.device) -> dict:
    return {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__, "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count()}


class Timer:
    def __init__(self):
        self.t0, self.stages = time.time(), {}

    def stage(self, name: str, start: float) -> float:
        dt = time.time() - start
        self.stages[name] = round(self.stages.get(name, 0.0) + dt, 1)
        return dt

    def elapsed(self) -> float:
        return round(time.time() - self.t0, 1)


def make_log(path: Path | None):
    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if path is not None:
            with open(path, "a") as f:
                f.write(line + "\n")
    return log


def match_polarity_molecules(train_keys: list[str], polarity: dict[str, tuple[bool, bool]], synthetic: set[str], seed: int) -> tuple[list[str], dict]:
    """E6: the training molecules with the positive-only ones subsampled so that the molecules with positive-mode spectra
    (those with both polarities plus the kept positive-only ones) equal in number the molecules with a negative-mode
    spectrum. With N the molecules that have a negative-mode spectrum, B those with both polarities and P those with
    positive-mode spectra only, a random subset of the positive-only molecules of size max(N - B, 0) is kept (a fresh
    generator at `seed`) and the rest leave training; every spectrum of every kept molecule stays, the order of the
    keys is preserved, and molecules with neither polarity (no adduct in the vocabulary) are untouched. Returns the
    kept keys and the counts, overall and for the enveda-180-only molecules (`synthetic`)."""
    neg = [k for k in train_keys if polarity.get(k, (False, False))[0]]
    both = [k for k in neg if polarity[k][1]]
    pos_only = [k for k in train_keys if polarity.get(k, (False, False))[1] and not polarity[k][0]]
    if not neg:
        raise ValueError("match_polarity_molecules: no training molecule has a negative-mode spectrum, nothing to match")
    n_keep = min(max(len(neg) - len(both), 0), len(pos_only))
    rng = np.random.default_rng(seed)
    kept = {pos_only[i] for i in rng.choice(len(pos_only), n_keep, replace=False)} if n_keep < len(pos_only) else set(pos_only)
    dropped = set(pos_only) - kept
    out = [k for k in train_keys if k not in dropped]

    def counts(keys: set | None) -> dict:
        f = (lambda k: True) if keys is None else (lambda k: k in keys)
        return {"negative_molecules": sum(map(f, neg)), "both_molecules": sum(map(f, both)), "positive_only_molecules": sum(map(f, pos_only)),
                "positive_only_kept": sum(map(f, kept)), "positive_only_dropped": sum(map(f, dropped)),
                "no_polarity_molecules": sum(f(k) for k in train_keys if not any(polarity.get(k, (False, False)))),
                "train_molecules_before": sum(map(f, train_keys)), "train_molecules_after": sum(map(f, out))}

    return out, {**counts(None), "enveda180": counts(synthetic), "seed": seed}


SIMULATED_SEED_OFFSET = 7919  # the simulated batches' own generator (sampling, condition dropout, negatives): seed + this


def simulated_molecules(cfg: Config, library_keys: set, ex: set, log, mol_table_path: Path | None = None) -> tuple[list[str], FingerprintSet, dict]:
    """The simulated structures admitted as training molecules, in their table's order, with their fingerprints and the
    counts: not a library molecule (it has measured spectra), not a benchmark key or one of its pool aliases
    (ranker.negatives.negative_exclusions: what the negatives leave out, the positives leave out too), not in
    cfg.simulated_exclude, and fingerprinted. cfg.n_simulated_molecules keeps the first N of them."""
    import pyarrow.parquet as pq
    if mol_table_path is None:
        _, mol_table_path = resolve_simulated_sources(cfg.simulated, cfg.simulated_molecules)
    t = pq.read_table(mol_table_path, columns=["molecule_key", "smiles"])
    keys, smiles = t.column("molecule_key").to_pylist(), t.column("smiles").to_pylist()
    if len(set(keys)) != len(keys):
        raise ValueError(f"{mol_table_path}: a molecule key occurs twice")
    banned = negative_exclusions(cfg.exclude_keys) | ex
    listed = {line.strip() for line in open(cfg.simulated_exclude) if line.strip()} if cfg.simulated_exclude else set()
    if cfg.strict_exclude_14:
        banned14 = {k[:14] for k in banned}
        lib14 = {k[:14] for k in library_keys}
        listed14 = {k[:14] for k in listed}
        counts = {
            "table_molecules": len(keys),
            "library_molecules": sum(k in library_keys or k[:14] in lib14 for k in keys),
            "benchmark_keys_or_aliases": sum(k in banned or k[:14] in banned14 for k in keys),
            "listed_exclusions": sum(k in listed or k[:14] in listed14 for k in keys),
        }
        keep = [
            (k, s) for k, s in zip(keys, smiles)
            if k not in library_keys and k[:14] not in lib14
            and k not in banned and k[:14] not in banned14
            and k not in listed and k[:14] not in listed14
        ]
    else:
        counts = {"table_molecules": len(keys), "library_molecules": sum(k in library_keys for k in keys), "benchmark_keys_or_aliases": sum(k in banned for k in keys),
                  "listed_exclusions": sum(k in listed for k in keys)}
        keep = [(k, s) for k, s in zip(keys, smiles) if k not in library_keys and k not in banned and k not in listed]
    if cfg.n_simulated_molecules is not None:
        keep = keep[:cfg.n_simulated_molecules]
    fps = ensure_fingerprints(Path(cfg.fingerprints_dir) / "simulated.parquet", [k for k, _ in keep], [s for _, s in keep], cfg.processes, log)
    kept = [k for k, _ in keep if k in fps]
    counts.update({"without_fingerprint": len(keep) - len(kept), "molecules": len(kept)})
    log(f"simulated molecules: {counts['table_molecules']:,} in the table; {counts['library_molecules']:,} library molecules, {counts['benchmark_keys_or_aliases']:,} "
        f"benchmark keys or aliases and {counts['listed_exclusions']:,} listed left out; {counts['without_fingerprint']} without a fingerprint; {len(kept):,} admitted")
    return kept, fps, counts


def simulated_groups(mol_table_path, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The formula key (0 for none) and the PubChem-only flag of each of `keys`, from the simulated molecule table's
    formula_key and source columns (pipeline/results/simulated_finetune/scripts/isomer_table.py on main)."""
    import pyarrow.parquet as pq
    t = pq.read_table(mol_table_path, columns=["molecule_key", "formula_key", "source"]).to_pydict()
    of = {k: (f or 0, s == "pubchem_only") for k, f, s in zip(t["molecule_key"], t["formula_key"], t["source"])}
    got = [of[k] for k in keys]
    return np.array([f for f, _ in got], np.uint64), np.array([p for _, p in got], bool)


def near_duplicate_partners(path, index: dict[str, int], lo: int, hi: int) -> tuple[dict[int, np.ndarray], int]:
    """Molecule index -> the indices of its near-duplicates, from a table of key pairs (key_a, key_b), both among the
    training molecules [lo, hi); and the number of such pairs."""
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["key_a", "key_b"]).to_pydict()
    pairs = [(index[a], index[b]) for a, b in zip(t["key_a"], t["key_b"]) if a != b and lo <= index.get(a, -1) < hi and lo <= index.get(b, -1) < hi]
    unique = {(min(a, b), max(a, b)) for a, b in pairs}
    out: dict[int, list] = {}
    for a, b in unique:
        out.setdefault(a, []).append(b)
        out.setdefault(b, []).append(a)
    return {k: np.array(sorted(v), np.int64) for k, v in out.items()}, len(unique)


def epoch_batches(sampler: MoleculeSampler, sim_sampler: SubsetSampler | None, offset: int):
    """(molecule indices, spectrum rows, simulated?) per batch of an epoch: the library's batches as `sampler` cuts
    them, with the simulated molecules' batches (their indices moved by `offset`, the first simulated molecule's) spread
    evenly among them. A batch holds one kind only: in a mixed batch a measured spectrum's negatives would include the
    simulated structures, none of which is ever its positive, so membership of the simulated list would be a label."""
    if sim_sampler is None:
        for mols, rows in sampler.epoch():
            yield mols, rows, False
        return
    real, sim = sampler.epoch(), sim_sampler.epoch()
    for kind in interleave(sampler.batches_per_epoch(), sim_sampler.batches_per_epoch()):
        got = next(sim if kind else real, None)
        if got is not None:
            yield (got[0] + offset if kind else got[0]), got[1], bool(kind)


class Data:
    """Everything the loop reads: spectra, molecules, fingerprints, pool windows."""

    def __init__(self, cfg: Config, log):
        timer = time.time()
        ex = negative_exclusions(cfg.exclude_keys) if cfg.strict_exclude_14 else exclude_keys(cfg.exclude_keys)
        ex14 = {k[:14] for k in ex} if cfg.strict_exclude_14 else None
        row_keys, row_smiles = read_molecule_table(cfg.library, log)
        smiles_of = {}
        for k, s in zip(row_keys, row_smiles):
            smiles_of.setdefault(k, s)
        train_keys, val_keys = molecule_split(row_keys, ex, cfg.n_val_molecules, cfg.n_train_molecules, exclude_14=ex14)
        _, e180 = library_key_sets(cfg.library, cfg.pool_cache_dir or Path(cfg.fingerprints_dir).parent, log)
        fps = ensure_fingerprints(Path(cfg.fingerprints_dir) / "library.parquet", train_keys + val_keys, [smiles_of[k] for k in train_keys + val_keys], cfg.processes, log)
        dropped = [k for k in train_keys + val_keys if k not in fps]
        train_keys = [k for k in train_keys if k in fps]
        val_keys = [k for k in val_keys if k in fps]
        polarity_counts = None
        if cfg.match_polarity_molecules:  # E6: after the benchmark exclusion, the split and the fingerprint check; before the sampler
            train_keys, polarity_counts = match_polarity_molecules(train_keys, molecule_polarities(cfg.library, set(train_keys), log), e180, cfg.seed)
            c, e = polarity_counts, polarity_counts["enveda180"]
            log(f"polarity match: {c['negative_molecules']:,} training molecules have a negative-mode spectrum ({c['both_molecules']:,} both polarities), "
                f"{c['positive_only_molecules']:,} positive only: {c['positive_only_kept']:,} kept, {c['positive_only_dropped']:,} dropped (seed {cfg.seed}), "
                f"{c['no_polarity_molecules']:,} with neither; {c['train_molecules_after']:,} of {c['train_molecules_before']:,} remain; enveda-180 only: "
                f"{e['negative_molecules']:,} negative ({e['both_molecules']:,} both), {e['positive_only_molecules']:,} positive only, {e['positive_only_kept']:,} kept, "
                f"{e['positive_only_dropped']:,} dropped, {e['train_molecules_after']:,} of {e['train_molecules_before']:,} remain")
        # the training molecules are the library's, then the simulated ones (none without cfg.simulated); validation is
        # library molecules only. [0, n_library_train) library, [n_library_train, n_train) simulated, then validation
        self.fast_data = bool(cfg.fast_path) if cfg.fast_data is None else bool(cfg.fast_data)
        self.n_library_train = len(train_keys)
        sim_keys, sim_counts, sim_sources, sim_mol_path = [], None, [], None
        if cfg.simulated:
            sim_sources, sim_mol_path = resolve_simulated_sources(cfg.simulated, cfg.simulated_molecules)
            sim_keys, sim_fps, sim_counts = simulated_molecules(cfg, set(row_keys), ex, log, mol_table_path=sim_mol_path)
            fps = fps.merge(sim_fps)
            train_keys = train_keys + sim_keys
        self.molecules = train_keys + val_keys
        self.n_train, self.n_val = len(train_keys), len(val_keys)
        self.index = {k: i for i, k in enumerate(self.molecules)}
        if len(self.index) != len(self.molecules):
            raise RuntimeError("a molecule key occurs twice among the training and validation molecules")
        self.library_fps = fps
        self.mol_fp_idx = np.fromiter((fps.index[k] for k in self.molecules), dtype=np.int64, count=len(self.molecules))
        self.masses = fps.mass[self.mol_fp_idx]
        self.synthetic = np.fromiter((k in e180 for k in self.molecules), bool, len(self.molecules))  # enveda-180 only
        self.simulated = np.zeros(len(self.molecules), bool)
        self.simulated[self.n_library_train:self.n_train] = True
        log(f"molecules: {self.n_library_train:,} training, {self.n_val:,} validation, {len(ex):,} benchmark keys excluded, {len(dropped)} dropped (no fingerprint)"
            + (f"; {len(sim_keys):,} simulated training molecules ({len(sim_sources)} source(s))" if cfg.simulated else ""))
        self.store = load_spectra(cfg.library, set(self.molecules), self.index, row_keys, log=log)
        n_library_spectra = self.store.n
        sim_source_ids, sim_source_counts = None, None
        if sim_keys:
            sim_store, sim_source_ids, sim_source_counts = load_simulated(
                sim_sources, set(sim_keys), self.index, log=log, return_sources=True
            )
            self.store = SpectrumStore.concat([self.store, sim_store])
            del sim_store
        if cfg.intensity_transform not in INTENSITY_TRANSFORMS:
            raise ValueError(f"unknown intensity_transform {cfg.intensity_transform!r}; choose from {INTENSITY_TRANSFORMS}")
        self.store.intensity_transform = cfg.intensity_transform
        self.rows = self.store.rows_by_molecule(len(self.molecules))
        empty = [i for i, r in enumerate(self.rows) if len(r) == 0]
        if empty:
            raise RuntimeError(f"{len(empty)} molecules have no spectra after loading")
        # Optional within-molecule adduct weighting for real library spectra (Ranker-v2 v2)
        self.lib_row_sampling = None
        if cfg.library_adduct_weights and self.n_library_train > 0:
            lib_w_map = parse_library_adduct_weights(cfg.library_adduct_weights)
            if lib_w_map is not None:
                self.lib_row_sampling = build_row_sampling_cdfs(
                    self.rows[:self.n_library_train], self.store.adduct, lib_w_map, len(ADDUCT_VOCAB)
                )
                log(f"library weighted adduct sampling: {cfg.library_adduct_weights}")
        # Optional weighted per-adduct / per-source sampling for multi-polarity simulated data (Exp 2a)
        self.sim_row_sampling = None
        if sim_keys and cfg.simulated_adduct_weights:
            src_names = [name for name, _ in sim_sources]
            parsed_w = parse_simulated_adduct_weights(cfg.simulated_adduct_weights, src_names)
            if parsed_w is not None:
                mode, weight_map = parsed_w
                if mode == "source":
                    full_groups = np.full(self.store.n, -1, dtype=np.int64)
                    full_groups[n_library_spectra:] = sim_source_ids
                    n_groups = len(src_names)
                else:
                    full_groups = self.store.adduct
                    n_groups = len(ADDUCT_VOCAB)
                self.sim_row_sampling = build_row_sampling_cdfs(
                    self.rows[self.n_library_train:self.n_train], full_groups, weight_map, n_groups
                )
                log(f"simulated weighted sampling ({mode}): {cfg.simulated_adduct_weights}")
        lib_rows = self.store.molecule[:n_library_spectra]  # the library's rows come first in the store
        syn_train, syn_val = int(self.synthetic[:self.n_train].sum()), int(self.synthetic[self.n_train:].sum())
        syn_spectra = int(self.synthetic[lib_rows[lib_rows < self.n_train]].sum())
        n_train_spectra = int((lib_rows < self.n_train).sum())
        self.source_counts = {"enveda180_train_molecules": syn_train, "enveda180_train_spectra": syn_spectra, "train_spectra": n_train_spectra,
                              "enveda180_val_molecules": syn_val}
        if cfg.library_adduct_weights:
            self.source_counts["library_adduct_weights"] = cfg.library_adduct_weights
        if polarity_counts is not None:  # only when the flag is on, so the default path's record is unchanged
            self.source_counts["polarity_match"] = polarity_counts
        if sim_counts is not None:  # only with simulated spectra, so the default path's record is unchanged
            self.source_counts["simulated"] = {
                **sim_counts,
                "library_train_molecules": self.n_library_train,
                "spectra": self.store.n - n_library_spectra,
                "sources": sim_source_counts or {},
                "adduct_weights": cfg.simulated_adduct_weights or "uniform",
            }
        # isomer batches: the simulated molecules' formulas and kinds, and their near-duplicates (both only when asked for)
        self.sim_formulas, self.sim_pubchem_only, self.near_duplicates = None, None, {}
        if sim_keys and cfg.simulated_groups:
            self.sim_formulas, self.sim_pubchem_only = simulated_groups(sim_mol_path, sim_keys)
        if sim_keys and cfg.simulated_near_duplicates:
            self.near_duplicates, n_pairs = near_duplicate_partners(cfg.simulated_near_duplicates, self.index, self.n_library_train, self.n_train)
            self.source_counts["simulated"]["near_duplicate_pairs"] = n_pairs
            log(f"near-duplicate simulated pairs: {n_pairs:,}, among {len(self.near_duplicates):,} simulated molecules")
        log(f"enveda-180 only: {syn_train:,} of {self.n_library_train:,} training molecules ({syn_train / max(self.n_library_train, 1):.1%}), "
            f"{syn_spectra:,} of {n_train_spectra:,} training spectra ({syn_spectra / max(n_train_spectra, 1):.1%}); {syn_val:,} of {self.n_val:,} validation molecules")
        # the pool and the windows (negatives for training molecules, candidates for validation molecules)
        pool_table = load_pool(cfg.pool, cfg.pool_tiers, cfg.pool_cache_dir or Path(cfg.fingerprints_dir).parent, log)
        self.pool = PoolArrays(pool_table)
        # negatives never include a benchmark key or one of its pool aliases (ranker.negatives.negative_exclusions)
        neg_ex = negative_exclusions(cfg.exclude_keys)
        self.windows = Windows.build(
            self.pool, self.masses, self.molecules, neg_ex, cfg.ppm, set(row_keys),
            strict_exclude_14=cfg.strict_exclude_14,
        )
        if cfg.strict_exclude_14 and self.n_train > 0 and self.n_val > 0:
            # Also exclude validation molecules (and their 14-char prefixes) from training pool_A negative windows
            # while leaving validation windows [offsets[n_train]:] completely untouched.
            val_set_w = set(val_keys)
            val14_w = {k[:14] for k in val_set_w}
            is_val_pool = np.fromiter(
                (k in val_set_w or k[:14] in val14_w for k in self.pool.keys),
                bool,
                self.pool.n,
            )
            train_end = int(self.windows.offsets[self.n_train])
            if train_end > 0:
                self.windows.is_benchmark[:train_end] |= is_val_pool[self.windows.rows[:train_end]]
        train_rows = self.windows.rows[self.windows.offsets[0]:self.windows.offsets[self.n_train]]
        train_flags = (~self.windows.is_self & ~self.windows.is_benchmark)[:len(train_rows)]
        n_neg = int(train_flags.sum())
        self.negatives_library_share = float(self.windows.is_library[:len(train_rows)][train_flags].mean()) if n_neg else 0.0
        self.source_counts.update({"train_window_negatives": n_neg, "train_window_negatives_library_share": self.negatives_library_share})
        needed = set()
        if cfg.hard_negatives:
            needed.update(self.windows.rows[self.windows.offsets[0]:self.windows.offsets[self.n_train]].tolist())
        needed.update(self.windows.rows[self.windows.offsets[self.n_train]:].tolist())
        needed = np.array(sorted(needed), dtype=np.int64)
        self.pool_fps = ensure_fingerprints(Path(cfg.fingerprints_dir) / f"pool_{cfg.pool_tiers}.parquet", [self.pool.keys[i] for i in needed],
                                            [self.pool.smiles[i] for i in needed], cfg.processes, log)
        pool_fp_index = self.pool_fps.index
        self.pool_fp_idx = np.fromiter((pool_fp_index.get(k, -1) for k in self.pool.keys), dtype=np.int64, count=self.pool.n)
        valid = self.pool_fp_idx >= 0 if len(needed) else np.zeros(self.pool.n, bool)
        raw_sizes = self.windows.sizes()
        # rows without a fingerprint leave the windows: parse failures, and every training-window row when there are
        # no hard negatives (those windows are then unused)
        self.windows = self.windows.subset(valid[self.windows.rows])
        val_self = sum(bool(self.windows.flags_of(i)[0].any()) for i in range(self.n_train, self.n_train + self.n_val))
        log(f"pool tiers {cfg.pool_tiers}: {self.pool.n:,} rows; windows at {cfg.ppm} ppm: median {np.median(raw_sizes[:self.n_train]) if self.n_train else 0:.0f} rows "
            f"(train{'' if cfg.hard_negatives else ', not fingerprinted: no hard negatives'}), {np.median(raw_sizes[self.n_train:]) if self.n_val else 0:.0f} (val); "
            f"the answer is in {val_self:,} of {self.n_val:,} validation windows; {len(self.pool_fps.failures)} pool SMILES failed to parse; "
            f"library molecules are {self.negatives_library_share:.1%} of the {n_neg:,} training-window negatives ({time.time() - timer:.0f} s)")
        # tier-B negatives (docs/rankers/ranker_tierb_negatives.md): the pool's tier-B rows, drawn from in the curriculum's steps
        self.tier_b = None
        if cfg.tier_b_negatives():
            # the tier-B draw leaves out the same keys as the tier-A windows: the benchmark's keys and their pool aliases
            # (ranker.negatives.negative_exclusions; main's rule since 2 November, merged into this sampler on branch ranker-b75)
            self.tier_b = TierBSampler.load(cfg.pool, negative_exclusions(cfg.exclude_keys), log)
            lo, hi = self.tier_b.window_bounds(self.masses[:self.n_train], cfg.ppm)
            sizes_b = hi - lo
            library_rows = int(pc.is_in(self.tier_b.keys, value_set=pa.array(sorted(set(row_keys)), self.tier_b.keys.type)).to_numpy(zero_copy_only=False).sum())
            self.source_counts["tier_b"] = {"rows": self.tier_b.n, "benchmark_rows": int(self.tier_b.is_benchmark.sum()), "library_rows": library_rows,
                                            "train_windows_without_tier_b": int((sizes_b == 0).sum()), "train_window_median": float(np.median(sizes_b)) if len(sizes_b) else 0.0,
                                            "train_window_p90": float(np.percentile(sizes_b, 90)) if len(sizes_b) else 0.0}
            c = self.source_counts["tier_b"]
            log(f"tier-B negatives: {c['rows']:,} tier-B rows ({c['benchmark_rows']} benchmark keys, {c['library_rows']} library keys); training windows at "
                f"{cfg.ppm} ppm: median {c['train_window_median']:.0f}, p90 {c['train_window_p90']:.0f} tier-B rows, {c['train_windows_without_tier_b']:,} without one")
        # Exact same-formula constitutional isomer hard negatives (Experiment 2b, opt-in)
        self.exact_sampler = None
        if cfg.exact_formula_negatives:
            self.exact_sampler = ExactFormulaSampler.load(
                cfg.exact_formula_negatives,
                cfg.train_molecule_formulas,
                self.molecules[:self.n_train],
                self.library_fps,
                self.pool_fps,
                neg_ex,
                cfg.fingerprints_dir,
                cfg.processes,
                cfg.smoke,
                log,
                val_keys=set(val_keys) if cfg.strict_exclude_14 else None,
            )
            self.source_counts["exact_formula"] = self.exact_sampler.summary()
        # Optional exact-formula PubChem-inclusive validation candidate panel
        self.val_exact_panel = None
        if cfg.val_exact_formula_panel:
            self.val_exact_panel = ValExactFormulaPanel.load(
                cfg.val_exact_formula_panel,
                val_keys,
                self.library_fps,
                self.pool_fps,
                cfg.fingerprints_dir,
                cfg.processes,
                train_formulas_path=cfg.train_molecule_formulas,
                log=log,
            )
            self.source_counts["val_exact_formula_panel"] = self.val_exact_panel.summary()
        if cfg.strict_exclude_14:
            banned_all = neg_ex | ex
            banned14_all = {k[:14] for k in banned_all}
            val_set_audit = set(val_keys)
            val14_audit = {k[:14] for k in val_set_audit}
            leak_mols = sum(1 for k in self.molecules if k in banned_all or k[:14] in banned14_all)
            t_rows_win = self.windows.rows[self.windows.offsets[0]:self.windows.offsets[self.n_train]]
            t_neg_flags = (~self.windows.is_self & ~self.windows.is_benchmark)[:len(t_rows_win)]
            uniq_win_neg_rows = np.unique(t_rows_win[t_neg_flags]) if len(t_rows_win) else np.zeros(0, np.int64)
            leak_win = sum(
                1 for r in uniq_win_neg_rows.tolist()
                if self.pool.keys[r] in banned_all or self.pool.keys[r][:14] in banned14_all
            )
            leak_win_val = sum(
                1 for r in uniq_win_neg_rows.tolist()
                if self.pool.keys[r] in val_set_audit or self.pool.keys[r][:14] in val14_audit
            )
            leak_panel = 0
            if self.val_exact_panel is not None:
                leak_panel = sum(
                    1 for k in self.val_exact_panel.cand_keys
                    if k in banned_all or k[:14] in banned14_all
                )
            if leak_mols or leak_win or leak_win_val or leak_panel:
                raise RuntimeError(
                    f"strict_exclude_14 zero-leakage audit FAILED: molecules={leak_mols}, "
                    f"pool_windows={leak_win}, pool_windows_val={leak_win_val}, val_exact_panel={leak_panel}"
                )
            self.source_counts["zero_leakage_audit"] = {
                "banned_keys": len(banned_all),
                "banned_14": len(banned14_all),
                "molecules_checked": len(self.molecules),
                "molecules_leaked": 0,
                "pool_window_negatives_leaked": 0,
                "pool_window_val_leaked": 0,
                "val_exact_panel_leaked": 0,
                "exact_formula_leaked": 0 if self.exact_sampler is not None else None,
            }
            log(f"zero-leakage audit (strict 14-char): PASS (0 leaks across {len(self.molecules):,} mols, "
                f"{len(uniq_win_neg_rows):,} pool negs, banned={len(banned_all):,})")

    def structure_features(self, molecule_indices) -> torch.Tensor:
        if self.fast_data:
            return self.library_fps.tensor(self.mol_fp_idx[np.asarray(molecule_indices, dtype=np.int64)], by_key=False)
        return self.library_fps.tensor([self.molecules[i] for i in molecule_indices])

    def pool_features(self, pool_rows) -> torch.Tensor:
        if self.fast_data:
            return self.pool_fps.tensor(self.pool_fp_idx[np.asarray(pool_rows, dtype=np.int64)], by_key=False)
        return self.pool_fps.tensor([self.pool.keys[i] for i in pool_rows])


class ValExactFormulaPanel:
    """Exact-formula (PubChem-inclusive) validation candidate panel loaded from parquet.

    Supports two clean parquet schemas (auto-detected by column names):
      - Schema A (explicit panel): `(molecule_key | molecule_id, candidate_key | key, [smiles], [is_answer],
        [pubchem_only | annotated])` listing each validation molecule's candidate structures directly.
      - Schema B (formula table): `(formula_key, molecule_key, smiles, [annotated], [inchikey14])` grouping all
        isomers per `formula_key` (matching validation molecules present in the table or `train_formulas_path`).
    """

    def __init__(
        self,
        val_positions: np.ndarray,
        offsets: np.ndarray,
        cand_idx: np.ndarray,
        is_answer: np.ndarray,
        is_pubchem_only: np.ndarray,
        cand_keys: list[str],
        fp_src: np.ndarray,
        fp_pos: np.ndarray,
        fp_sets: tuple[FingerprintSet, FingerprintSet, FingerprintSet],
        summary_dict: dict,
    ):
        self.val_positions = val_positions.astype(np.int64, copy=False)
        self.offsets = offsets.astype(np.int64, copy=False)
        self.cand_idx = cand_idx.astype(np.int64, copy=False)
        self.is_answer = is_answer.astype(bool, copy=False)
        self.is_pubchem_only = is_pubchem_only.astype(bool, copy=False)
        self.cand_keys = cand_keys
        self.n_unique_cands = len(cand_keys)
        self.fp_src = fp_src.astype(np.int8, copy=False)
        self.fp_pos = fp_pos.astype(np.int32, copy=False)
        self.fp_sets = fp_sets
        self._summary = summary_dict

    def summary(self) -> dict:
        return dict(self._summary)

    def features(self, indices) -> torch.Tensor:
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return torch.zeros((0, FP_BITS), dtype=torch.float32)
        out = np.zeros((len(indices), FP_BITS), dtype=np.float32)
        srcs = self.fp_src[indices]
        poss = self.fp_pos[indices]
        for s_id, fp_set in enumerate(self.fp_sets):
            m = srcs == s_id
            if m.any():
                out[m] = fp_set.dense_rows(poss[m])
        return torch.from_numpy(out)

    @classmethod
    def load(
        cls,
        path,
        val_keys: list[str],
        library_fps: FingerprintSet,
        pool_fps: FingerprintSet,
        fingerprints_dir="",
        processes: int = 4,
        train_formulas_path: str = "",
        log=print,
    ) -> "ValExactFormulaPanel":
        import pyarrow.parquet as pq

        panel_path = Path(path)
        if not panel_path.is_file():
            raise FileNotFoundError(f"missing validation exact-formula panel: {panel_path}")
        cols = set(pq.read_schema(panel_path).names)
        val_index = {k: i for i, k in enumerate(val_keys)}

        # per_val[j] = list of (cand_key, is_answer, is_pubchem_only)
        per_val: dict[int, list[tuple[str, bool, bool]]] = {}
        smiles_map: dict[str, str] = {}

        if "candidate_key" in cols or "key" in cols:
            mol_col = "molecule_key" if "molecule_key" in cols else ("molecule_id" if "molecule_id" in cols else None)
            cand_col = "candidate_key" if "candidate_key" in cols else "key"
            if mol_col is None:
                raise ValueError(f"{panel_path}: explicit panel requires 'molecule_key' or 'molecule_id' column")
            read_cols = [mol_col, cand_col] + [c for c in ("smiles", "is_answer", "pubchem_only", "annotated") if c in cols]
            tbl = pq.read_table(panel_path, columns=read_cols)
            if val_keys and tbl.num_rows > 0:
                val_arr = pa.array(val_keys, type=tbl.column(mol_col).type)
                tbl = tbl.filter(pc.is_in(tbl.column(mol_col), value_set=val_arr))
            elif not val_keys:
                tbl = tbl.slice(0, 0)
            m_vals = tbl.column(mol_col).to_pylist()
            c_vals = tbl.column(cand_col).to_pylist()
            s_vals = tbl.column("smiles").to_pylist() if "smiles" in cols else [None] * tbl.num_rows
            ans_vals = _safe_bool_array(tbl.column("is_answer")) if "is_answer" in cols else None
            pub_vals = _safe_bool_array(tbl.column("pubchem_only")) if "pubchem_only" in cols else None
            ann_vals = _safe_bool_array(tbl.column("annotated")) if "annotated" in cols else None

            seen_pair: dict[tuple[int, str], int] = {}
            for i in range(tbl.num_rows):
                mk = m_vals[i]
                j = val_index.get(mk)
                if j is None:
                    continue
                ck = c_vals[i]
                if not ck:
                    continue
                smi = s_vals[i]
                if smi and ck not in smiles_map:
                    smiles_map[ck] = str(smi)
                ans = bool(ans_vals[i]) if ans_vals is not None else (ck == mk)
                if pub_vals is not None:
                    pub = bool(pub_vals[i])
                elif ann_vals is not None:
                    pub = not bool(ann_vals[i])
                else:
                    pub = False
                bucket = per_val.setdefault(j, [])
                pair = (j, ck)
                if pair in seen_pair:
                    pos_in_b = seen_pair[pair]
                    old_ck, old_ans, old_pub = bucket[pos_in_b]
                    bucket[pos_in_b] = (old_ck, old_ans or ans, old_pub and pub)
                else:
                    seen_pair[pair] = len(bucket)
                    bucket.append((ck, ans, pub))
        elif "formula_key" in cols and "molecule_key" in cols:
            mol_fk: dict[str, int] = {}
            mol_ik14: dict[str, str] = {}
            if train_formulas_path and Path(train_formulas_path).is_file():
                tmf_cols = set(pq.read_schema(train_formulas_path).names)
                if {"molecule_key", "formula_key"} <= tmf_cols:
                    req_tmf = ["molecule_key", "formula_key"] + (["inchikey14"] if "inchikey14" in tmf_cols else [])
                    tmf = pq.read_table(train_formulas_path, columns=req_tmf)
                    if val_keys and tmf.num_rows > 0:
                        tmf = tmf.filter(pc.is_in(tmf.column("molecule_key"), value_set=pa.array(val_keys, type=tmf.column("molecule_key").type)))
                    else:
                        tmf = tmf.slice(0, 0)
                    tmf_ik = tmf.column("inchikey14").to_pylist() if "inchikey14" in tmf_cols else [None] * tmf.num_rows
                    for mk, fk_raw, ik in zip(
                        tmf.column("molecule_key").to_pylist(),
                        tmf.column("formula_key").to_pylist(),
                        tmf_ik,
                    ):
                        fk = _safe_int_fk(fk_raw)
                        if mk in val_index and fk > 0:
                            mol_fk[mk] = fk
                            if ik:
                                mol_ik14[mk] = str(ik)[:14]

            read_cols = ["formula_key", "molecule_key"] + [c for c in ("smiles", "annotated", "pubchem_only", "inchikey14") if c in cols]
            tbl = pq.read_table(panel_path, columns=read_cols)
            if val_keys and tbl.num_rows > 0:
                val_rows_tbl = tbl.filter(pc.is_in(tbl.column("molecule_key"), value_set=pa.array(val_keys, type=tbl.column("molecule_key").type)))
                vr_ik = val_rows_tbl.column("inchikey14").to_pylist() if "inchikey14" in cols else [None] * val_rows_tbl.num_rows
                for mk, fk_raw, ik in zip(
                    val_rows_tbl.column("molecule_key").to_pylist(),
                    val_rows_tbl.column("formula_key").to_pylist(),
                    vr_ik,
                ):
                    fk = _safe_int_fk(fk_raw)
                    if fk > 0:
                        mol_fk[mk] = fk
                        if ik:
                            mol_ik14[mk] = str(ik)[:14]
            used_fks = sorted({fk for fk in mol_fk.values() if fk > 0})
            if used_fks and tbl.num_rows > 0:
                tbl = tbl.filter(pc.is_in(tbl.column("formula_key"), value_set=pa.array(used_fks, type=tbl.column("formula_key").type)))
            else:
                tbl = tbl.slice(0, 0)

            fks = tbl.column("formula_key").to_pylist()
            cks = tbl.column("molecule_key").to_pylist()
            smis = tbl.column("smiles").to_pylist() if "smiles" in cols else [None] * tbl.num_rows
            ann_vals = _safe_bool_array(tbl.column("annotated")) if "annotated" in cols else None
            pub_vals = _safe_bool_array(tbl.column("pubchem_only")) if "pubchem_only" in cols else None
            ik_vals = tbl.column("inchikey14").to_pylist() if "inchikey14" in cols else [None] * tbl.num_rows

            by_fk: dict[int, list[tuple[str, str, bool]]] = {}
            for i in range(tbl.num_rows):
                fk = _safe_int_fk(fks[i])
                ck = cks[i]
                if not ck or fk <= 0:
                    continue
                ik = str(ik_vals[i] or "")[:14]
                if smis[i] and ck not in smiles_map:
                    smiles_map[ck] = str(smis[i])
                if pub_vals is not None:
                    pub = bool(pub_vals[i])
                elif ann_vals is not None:
                    pub = not bool(ann_vals[i])
                else:
                    pub = False
                by_fk.setdefault(fk, []).append((ck, ik, pub))

            for j, vk in enumerate(val_keys):
                fk = mol_fk.get(vk, 0)
                rows_fk = by_fk.get(fk)
                if not rows_fk:
                    continue
                vk_ik = mol_ik14.get(vk, "") or vk[:14]
                seen_k: dict[str, int] = {}
                bucket: list[tuple[str, bool, bool]] = []
                has_ans = False
                for ck, ik, pub in rows_fk:
                    ans = (ck == vk) or (bool(ik) and ik == vk_ik)
                    has_ans = has_ans or ans
                    if ck in seen_k:
                        pos_in_b = seen_k[ck]
                        old_ck, old_ans, old_pub = bucket[pos_in_b]
                        bucket[pos_in_b] = (old_ck, old_ans or ans, old_pub and pub)
                    else:
                        seen_k[ck] = len(bucket)
                        bucket.append((ck, ans, pub))
                if not has_ans and vk in library_fps:
                    bucket.append((vk, True, False))
                # Deterministic key order so injected answers carry zero index-0 tie bias
                bucket.sort(key=lambda item: item[0])
                per_val[j] = bucket
        else:
            raise ValueError(
                f"{panel_path}: unsupported validation panel schema {sorted(cols)}; "
                "expected (molecule_key, candidate_key, ...) or (formula_key, molecule_key, smiles, ...)"
            )

        all_cand_keys = sorted({ck for bucket in per_val.values() for ck, _, _ in bucket})
        lib_idx, pool_idx = library_fps.index, pool_fps.index
        missing_keys: list[str] = []
        missing_smiles: list[str] = []
        for ck in all_cand_keys:
            if ck not in lib_idx and ck not in pool_idx:
                smi = smiles_map.get(ck)
                if smi:
                    missing_keys.append(ck)
                    missing_smiles.append(smi)

        if missing_keys:
            if fingerprints_dir:
                panel_fps = ensure_fingerprints(Path(fingerprints_dir) / "val_exact_panel.parquet", missing_keys, missing_smiles, processes, log)
            else:
                panel_fps = FingerprintSet.compute(missing_keys, missing_smiles, processes=processes)
        else:
            panel_fps = FingerprintSet.empty()
        panel_idx = panel_fps.index

        cand_keys_kept: list[str] = []
        fp_src_list: list[int] = []
        fp_pos_list: list[int] = []
        cand_to_id: dict[str, int] = {}
        for ck in all_cand_keys:
            p = lib_idx.get(ck)
            if p is not None:
                cand_to_id[ck] = len(cand_keys_kept); cand_keys_kept.append(ck); fp_src_list.append(0); fp_pos_list.append(p)
                continue
            p = pool_idx.get(ck)
            if p is not None:
                cand_to_id[ck] = len(cand_keys_kept); cand_keys_kept.append(ck); fp_src_list.append(1); fp_pos_list.append(p)
                continue
            p = panel_idx.get(ck)
            if p is not None:
                cand_to_id[ck] = len(cand_keys_kept); cand_keys_kept.append(ck); fp_src_list.append(2); fp_pos_list.append(p)

        val_positions = np.array(sorted(per_val.keys()), dtype=np.int64)
        offsets_list = [0]
        cand_idx_list: list[int] = []
        is_answer_list: list[bool] = []
        is_pub_list: list[bool] = []
        n_ans_present = 0
        for j in val_positions.tolist():
            rows_j = [(cand_to_id[ck], ans, pub) for ck, ans, pub in per_val[j] if ck in cand_to_id]
            for cid, ans, pub in rows_j:
                cand_idx_list.append(cid)
                is_answer_list.append(ans)
                is_pub_list.append(pub)
            if any(ans for _, ans, _ in rows_j):
                n_ans_present += 1
            offsets_list.append(len(cand_idx_list))

        offsets = np.array(offsets_list, dtype=np.int64)
        cand_idx = np.array(cand_idx_list, dtype=np.int64)
        is_answer = np.array(is_answer_list, dtype=bool)
        is_pub = np.array(is_pub_list, dtype=bool)
        sizes = np.diff(offsets)
        pub_share = float(is_pub.mean()) if len(is_pub) else 0.0
        summary = {
            "path": str(panel_path),
            "val_molecules_covered": int(len(val_positions)),
            "val_molecules_total": int(len(val_keys)),
            "answer_present": int(n_ans_present),
            "candidates_unique": int(len(cand_keys_kept)),
            "panel_rows": int(len(cand_idx)),
            "window_median": float(np.median(sizes)) if len(sizes) else 0.0,
            "pubchem_only_share": round(pub_share, 4),
        }
        log(
            f"validation exact-formula panel: {summary['val_molecules_covered']:,}/{summary['val_molecules_total']:,} val molecules covered "
            f"({summary['answer_present']:,} with answer), median {summary['window_median']:.0f} candidates "
            f"({summary['pubchem_only_share']:.1%} PubChem-only, {summary['candidates_unique']:,} unique structures)"
        )
        return cls(
            val_positions,
            offsets,
            cand_idx,
            is_answer,
            is_pub,
            cand_keys_kept,
            np.array(fp_src_list, dtype=np.int8),
            np.array(fp_pos_list, dtype=np.int32),
            (library_fps, pool_fps, panel_fps),
            summary,
        )


def retrieval_summary(rr: np.ndarray, hit1: np.ndarray, hit25: np.ndarray, blind_rr: np.ndarray | None = None) -> dict:
    n = len(rr)
    mrr = float(rr.mean()) if n else 0.0
    out = {"n": int(n), "mrr@25": mrr, "hit@1": float(hit1.mean()) if n else 0.0, "hit@25": float(hit25.mean()) if n else 0.0}
    if blind_rr is not None:
        bmrr = float(blind_rr.mean()) if n else 0.0
        out["blind_mrr@25"] = bmrr
        out["gain_over_blind"] = mrr - bmrr
    return out


def selection_metric(val: dict, source: str = "pool_a") -> tuple[float, str]:
    """(the value early stopping and best.pt/best_ema.pt follow, its name).

    When `source == "exact_formula_panel"` and `val["exact_formula_panel"]` is populated, selects on the exact-formula
    PubChem-inclusive panel's `rest` MRR@25 (or overall if `rest` is empty); otherwise selects on the `pool_a` `rest`
    group's MRR@25 (or overall if `rest` is empty).
    """
    if source == "exact_formula_panel":
        ep = val.get("exact_formula_panel")
        if ep and ep.get("n"):
            rest = ep.get("groups", {}).get("rest", {})
            return (rest["mrr@25"], "exact_formula_panel.rest") if rest.get("n") else (ep["mrr@25"], "exact_formula_panel.overall")
    elif source != "pool_a":
        raise ValueError(f"unknown selection_source {source!r}; choose from {SELECTION_SOURCES}")
    rest = val.get("groups", {}).get("rest", {})
    return (rest["mrr@25"], "rest") if rest.get("n") else (val["mrr@25"], "overall")


def _pool_single_group(s: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Deterministic unit-normalized mean over finite, non-zero spectrum embeddings."""
    d = s.shape[1]
    if s.shape[0] == 0:
        return torch.zeros(d, dtype=torch.float32), False
    fin = torch.isfinite(s).all(dim=1)
    if not bool(fin.any()):
        return torch.zeros(d, dtype=torch.float32), False
    s_fin = s[fin].float()
    row_norms = s_fin.norm(dim=1)
    nz = torch.isfinite(row_norms) & (row_norms > 1e-12)
    if not bool(nz.any()):
        return torch.zeros(d, dtype=torch.float32), False
    s_unit = s_fin[nz] / row_norms[nz].unsqueeze(1)
    v = s_unit.mean(dim=0)
    nrm = float(v.norm().item())
    if not math.isfinite(nrm) or nrm <= 1e-12:
        return torch.zeros(d, dtype=torch.float32), False
    return v / nrm, True


def _pool_embeddings(spec_embs: torch.Tensor, offsets: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Deterministic normalized mean pooling over finite, non-zero embeddings per segment `[offsets[j]:offsets[j+1])`."""
    n_mol = len(offsets) - 1
    d = spec_embs.shape[1]
    out = torch.zeros((n_mol, d), dtype=torch.float32)
    valid = np.zeros(n_mol, dtype=bool)
    for j in range(n_mol):
        a, b = int(offsets[j]), int(offsets[j + 1])
        if b <= a:
            continue
        vec, ok = _pool_single_group(spec_embs[a:b])
        if ok:
            out[j] = vec
            valid[j] = True
    return out, valid


def _blind_vector(embs: torch.Tensor, valid: np.ndarray) -> tuple[torch.Tensor, bool]:
    """(L2-normalized mean query embedding across valid molecules, is_valid) for spectrum-blind control."""
    if not bool(np.asarray(valid).any()):
        return torch.zeros(embs.shape[1], dtype=torch.float32), False
    return _pool_single_group(embs[torch.from_numpy(np.asarray(valid, dtype=bool))])


def _rank_candidates(cand_mat: torch.Tensor, query_vec: torch.Tensor, is_answer: np.ndarray, is_valid: bool = True) -> tuple[float, int]:
    """Rank candidate rows by cosine with `query_vec` -> (RR@25, 1-based rank; (0.0, 0) on invalid query/answer)."""
    ans = np.asarray(is_answer, dtype=bool)
    if not is_valid or len(cand_mat) == 0 or not bool(ans.any()):
        return 0.0, 0
    scores = cand_mat @ query_vec
    fin = torch.isfinite(scores)
    if not bool(fin.all()):
        if not bool(fin[torch.from_numpy(ans)].any()):
            return 0.0, 0
        scores = torch.where(fin, scores, torch.full_like(scores, float("-inf")))
    order = torch.argsort(scores, descending=True, stable=True).numpy()
    rank = int(np.flatnonzero(ans[order])[0]) + 1
    return (1.0 / rank if rank <= 25 else 0.0), rank


def validate(
    model: PairModel,
    data: Data,
    rng: np.random.Generator | None,
    device: torch.device,
    batch_size: int = 256,
    val_mode: str = "deterministic_pooled",
    val_exact_panel: ValExactFormulaPanel | None = None,
    track_extended_adducts: bool = False,
) -> dict:
    """Evaluate validation retrieval (MRR@25, hit@1, hit@25, blind_mrr@25, gain_over_blind) overall, per source group
    (`rest`, `enveda180`), per tracked adduct (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, plus all 10 target
    adducts in `by_adduct_extended` when `track_extended_adducts=True`), per polarity (`pos_only`, `neg_only`, `dual`),
    and optionally on an exact-formula PubChem-inclusive validation panel.

    Default `val_mode="deterministic_pooled"` encodes ALL spectra of every validation molecule with zero dropout and
    pools them into one deterministic normalized mean embedding per molecule (zero per-epoch RNG variance).
    `val_mode="legacy_single"` reproduces the legacy single-random-spectrum draw via `rng`.
    """
    if val_mode not in VAL_MODES:
        raise ValueError(f"unknown val_mode {val_mode!r}; choose from {VAL_MODES}")
    adduct_list = EXTENDED_ADDUCTS if track_extended_adducts else TRACKED_ADDUCTS
    was_training = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        mols = np.arange(data.n_train, data.n_train + data.n_val)
        panel = val_exact_panel if val_exact_panel is not None else getattr(data, "val_exact_panel", None)
        if len(mols) == 0:
            empty = retrieval_summary(np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), np.zeros(0))
            out = {
                **empty,
                "val_mode": val_mode,
                "spectra_evaluated": 0,
                "groups": {"rest": dict(empty), "enveda180": dict(empty)},
                "by_adduct": {a: dict(empty) for a in TRACKED_ADDUCTS},
                "by_polarity": {p: dict(empty) for p in ("pos_only", "neg_only", "dual")},
            }
            if track_extended_adducts:
                out["by_adduct_extended"] = {a: dict(empty) for a in EXTENDED_ADDUCTS}
            if panel is not None:
                out["exact_formula_panel"] = {
                    **empty,
                    "answer_absent": 0,
                    "window_median": 0.0,
                    "pubchem_only_share": 0.0,
                    "groups": {"rest": dict(empty), "enveda180": dict(empty)},
                    "by_adduct": {a: dict(empty) for a in TRACKED_ADDUCTS},
                    "by_polarity": {p: dict(empty) for p in ("pos_only", "neg_only", "dual")},
                }
                if track_extended_adducts:
                    out["exact_formula_panel"]["by_adduct_extended"] = {a: dict(empty) for a in EXTENDED_ADDUCTS}
            return out

        if val_mode == "deterministic_pooled":
            per_mol_rows = [data.rows[int(m)] for m in mols]
        else:
            rng_use = rng if rng is not None else np.random.default_rng(0)
            per_mol_rows = [np.array([data.rows[int(m)][rng_use.integers(len(data.rows[int(m)]))]], dtype=np.int64) for m in mols]

        lengths = np.fromiter((len(r) for r in per_mol_rows), dtype=np.int64, count=len(mols))
        mol_off = np.concatenate([[0], np.cumsum(lengths)])
        all_rows = np.concatenate(per_mol_rows)
        all_adducts = data.store.adduct[all_rows]

        with torch.no_grad(), model.autocast(device):
            spec_embs = torch.cat(
                [
                    model.encode_spectra(
                        data.store.batch(all_rows[i:i + batch_size], condition_dropout=0.0, energy_dropout=0.0, fast=data.fast_data).to(device)
                    ).cpu().float()
                    for i in range(0, len(all_rows), batch_size)
                ],
                dim=0,
            )
            cand_rows = np.unique(data.windows.rows[data.windows.offsets[data.n_train]:])
            cand: dict[int, torch.Tensor] = {}
            for i in range(0, len(cand_rows), 4096):
                e = model.encode_structures(data.pool_features(cand_rows[i:i + 4096]).to(device)).cpu().float()
                for r, v in zip(cand_rows[i:i + 4096], e):
                    cand[int(r)] = v
            panel_emb = None
            if panel is not None and panel.n_unique_cands > 0:
                panel_parts = []
                for i in range(0, panel.n_unique_cands, 4096):
                    idx_chunk = np.arange(i, min(i + 4096, panel.n_unique_cands), dtype=np.int64)
                    panel_parts.append(model.encode_structures(panel.features(idx_chunk).to(device)).cpu().float())
                panel_emb = torch.cat(panel_parts, dim=0)

        mol_spec, valid_mol = _pool_embeddings(spec_embs, mol_off)
        blind_vec, blind_valid = _blind_vector(mol_spec, valid_mol)

        # Main pool_A window retrieval + spectrum-blind control
        rr = np.zeros(len(mols), dtype=np.float64)
        ranks = np.zeros(len(mols), dtype=np.int64)
        blind_rr = np.zeros(len(mols), dtype=np.float64)
        sizes = np.zeros(len(mols), dtype=np.int64)
        absent = 0
        for j, m in enumerate(mols):
            w = data.windows.rows_of(int(m))
            is_self, _ = data.windows.flags_of(int(m))
            sizes[j] = len(w)
            if len(w) == 0 or not is_self.any():
                absent += 1
                continue
            w_mat = torch.stack([cand[int(r)] for r in w])
            rr[j], ranks[j] = _rank_candidates(w_mat, mol_spec[j], is_self, bool(valid_mol[j]))
            blind_rr[j], _ = _rank_candidates(w_mat, blind_vec, is_self, blind_valid)

        hit1 = ranks == 1
        hit25 = (ranks >= 1) & (ranks <= 25)
        syn = data.synthetic[mols]

        # Molecule-level polarity slices (from all spectra of each validation molecule)
        pol_code = np.array([1 if adduct_polarity(a) == "positive" else (-1 if adduct_polarity(a) == "negative" else 0) for a in ADDUCT_VOCAB], dtype=np.int8)
        has_pos = np.zeros(len(mols), dtype=bool)
        has_neg = np.zeros(len(mols), dtype=bool)
        for j, m in enumerate(mols):
            pcodes = pol_code[data.store.adduct[data.rows[int(m)]]]
            has_pos[j] = bool((pcodes > 0).any())
            has_neg[j] = bool((pcodes < 0).any())
        pol_masks = {
            "pos_only": has_pos & ~has_neg,
            "neg_only": has_neg & ~has_pos,
            "dual": has_pos & has_neg,
        }

        # Per-adduct pooled embeddings & pool_A window evaluation (pure spectral skill for each adduct)
        adduct_pooled: dict[str, tuple[list[int], torch.Tensor, np.ndarray]] = {}
        by_adduct_all: dict[str, dict] = {}
        for ad_name in adduct_list:
            aid = ADDUCT_VOCAB.index(ad_name)
            ad_js: list[int] = []
            ad_vecs: list[torch.Tensor] = []
            ad_valids: list[bool] = []
            for j in range(len(mols)):
                a, b = int(mol_off[j]), int(mol_off[j + 1])
                sub_mask = all_adducts[a:b] == aid
                if not sub_mask.any():
                    continue
                s = spec_embs[a:b][torch.from_numpy(sub_mask)]
                vec, ok = _pool_single_group(s)
                ad_js.append(j)
                ad_vecs.append(vec)
                ad_valids.append(ok)
            if not ad_js:
                empty_ad = retrieval_summary(np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), np.zeros(0))
                by_adduct_all[ad_name] = empty_ad
                adduct_pooled[ad_name] = ([], torch.zeros((0, spec_embs.shape[1]), dtype=torch.float32), np.zeros(0, bool))
                continue
            ad_mat = torch.stack(ad_vecs)
            ad_valid_arr = np.array(ad_valids, dtype=bool)
            adduct_pooled[ad_name] = (ad_js, ad_mat, ad_valid_arr)
            ad_blind, ad_blind_ok = _blind_vector(ad_mat, ad_valid_arr)
            a_rr = np.zeros(len(ad_js), dtype=np.float64)
            a_ranks = np.zeros(len(ad_js), dtype=np.int64)
            a_brr = np.zeros(len(ad_js), dtype=np.float64)
            for k_i, j in enumerate(ad_js):
                m = int(mols[j])
                w = data.windows.rows_of(m)
                is_self, _ = data.windows.flags_of(m)
                if len(w) == 0 or not is_self.any():
                    continue
                w_mat = torch.stack([cand[int(r)] for r in w])
                a_rr[k_i], a_ranks[k_i] = _rank_candidates(w_mat, ad_mat[k_i], is_self, bool(ad_valid_arr[k_i]))
                a_brr[k_i], _ = _rank_candidates(w_mat, ad_blind, is_self, ad_blind_ok)
            by_adduct_all[ad_name] = retrieval_summary(a_rr, a_ranks == 1, (a_ranks >= 1) & (a_ranks <= 25), a_brr)

        out = retrieval_summary(rr, hit1, hit25, blind_rr)
        out.update({
            "val_mode": val_mode,
            "spectra_evaluated": int(len(all_rows)),
            "answer_absent": int(absent),
            "window_median": float(np.median(sizes)),
            "groups": {
                "rest": retrieval_summary(rr[~syn], hit1[~syn], hit25[~syn], blind_rr[~syn]),
                "enveda180": retrieval_summary(rr[syn], hit1[syn], hit25[syn], blind_rr[syn]),
            },
            "by_adduct": {a: by_adduct_all[a] for a in TRACKED_ADDUCTS},
            "by_polarity": {
                pname: retrieval_summary(rr[pm], hit1[pm], hit25[pm], blind_rr[pm])
                for pname, pm in pol_masks.items()
            },
        })
        if track_extended_adducts:
            out["by_adduct_extended"] = {a: by_adduct_all[a] for a in EXTENDED_ADDUCTS}

        # Optional exact-formula PubChem-inclusive validation panel
        if panel is not None:
            if len(panel.val_positions) > 0 and panel_emb is not None:
                vp = panel.val_positions
                p_valid = valid_mol[vp]
                p_blind, p_blind_ok = _blind_vector(mol_spec[vp], p_valid)
                p_rr = np.zeros(len(vp), dtype=np.float64)
                p_ranks = np.zeros(len(vp), dtype=np.int64)
                p_brr = np.zeros(len(vp), dtype=np.float64)
                p_sizes = np.zeros(len(vp), dtype=np.int64)
                p_absent = 0
                vp_pos_of_j = {int(j): idx for idx, j in enumerate(vp.tolist())}
                for idx, j in enumerate(vp.tolist()):
                    a, b = int(panel.offsets[idx]), int(panel.offsets[idx + 1])
                    c_ids = panel.cand_idx[a:b]
                    ans = panel.is_answer[a:b]
                    p_sizes[idx] = len(c_ids)
                    if len(c_ids) == 0 or not ans.any():
                        p_absent += 1
                        continue
                    w_mat = panel_emb[torch.from_numpy(c_ids)]
                    p_rr[idx], p_ranks[idx] = _rank_candidates(w_mat, mol_spec[j], ans, bool(valid_mol[j]))
                    p_brr[idx], _ = _rank_candidates(w_mat, p_blind, ans, p_blind_ok)
                p_h1 = p_ranks == 1
                p_h25 = (p_ranks >= 1) & (p_ranks <= 25)
                p_syn = syn[vp]
                p_by_adduct_all: dict[str, dict] = {}
                for ad_name in adduct_list:
                    ad_js, ad_mat, ad_valid_arr = adduct_pooled[ad_name]
                    cov = [(k_i, vp_pos_of_j[j]) for k_i, j in enumerate(ad_js) if j in vp_pos_of_j]
                    if not cov:
                        p_by_adduct_all[ad_name] = retrieval_summary(np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), np.zeros(0))
                        continue
                    cov_k = [x[0] for x in cov]
                    cov_idx = [x[1] for x in cov]
                    c_valid = ad_valid_arr[cov_k]
                    c_blind, c_blind_ok = _blind_vector(ad_mat[cov_k], c_valid)
                    ar = np.zeros(len(cov), dtype=np.float64)
                    ark = np.zeros(len(cov), dtype=np.int64)
                    ab = np.zeros(len(cov), dtype=np.float64)
                    for out_i, (k_i, p_idx) in enumerate(zip(cov_k, cov_idx)):
                        a, b = int(panel.offsets[p_idx]), int(panel.offsets[p_idx + 1])
                        c_ids = panel.cand_idx[a:b]
                        ans = panel.is_answer[a:b]
                        if len(c_ids) == 0 or not ans.any():
                            continue
                        w_mat = panel_emb[torch.from_numpy(c_ids)]
                        ar[out_i], ark[out_i] = _rank_candidates(w_mat, ad_mat[k_i], ans, bool(ad_valid_arr[k_i]))
                        ab[out_i], _ = _rank_candidates(w_mat, c_blind, ans, c_blind_ok)
                    p_by_adduct_all[ad_name] = retrieval_summary(ar, ark == 1, (ark >= 1) & (ark <= 25), ab)

                p_out = retrieval_summary(p_rr, p_h1, p_h25, p_brr)
                p_out.update({
                    "answer_absent": int(p_absent),
                    "window_median": float(np.median(p_sizes)) if len(p_sizes) else 0.0,
                    "pubchem_only_share": float(panel.is_pubchem_only.mean()) if len(panel.is_pubchem_only) else 0.0,
                    "groups": {
                        "rest": retrieval_summary(p_rr[~p_syn], p_h1[~p_syn], p_h25[~p_syn], p_brr[~p_syn]),
                        "enveda180": retrieval_summary(p_rr[p_syn], p_h1[p_syn], p_h25[p_syn], p_brr[p_syn]),
                    },
                    "by_adduct": {a: p_by_adduct_all[a] for a in TRACKED_ADDUCTS},
                    "by_polarity": {
                        pname: retrieval_summary(p_rr[pm[vp]], p_h1[pm[vp]], p_h25[pm[vp]], p_brr[pm[vp]])
                        for pname, pm in pol_masks.items()
                    },
                })
                if track_extended_adducts:
                    p_out["by_adduct_extended"] = {a: p_by_adduct_all[a] for a in EXTENDED_ADDUCTS}
                out["exact_formula_panel"] = p_out
            else:
                empty_p = retrieval_summary(np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), np.zeros(0))
                out["exact_formula_panel"] = {
                    **empty_p,
                    "answer_absent": 0,
                    "window_median": 0.0,
                    "pubchem_only_share": 0.0,
                    "groups": {"rest": dict(empty_p), "enveda180": dict(empty_p)},
                    "by_adduct": {a: dict(empty_p) for a in TRACKED_ADDUCTS},
                    "by_polarity": {p: dict(empty_p) for p in ("pos_only", "neg_only", "dual")},
                }
                if track_extended_adducts:
                    out["exact_formula_panel"]["by_adduct_extended"] = {a: dict(empty_p) for a in EXTENDED_ADDUCTS}

        return out
    finally:
        for mod, tr in was_training:
            mod.train(tr)


def _is_no_decay_param(mod: nn.Module, param_name: str, param: nn.Parameter) -> bool:
    """True for normalization weights/biases, biases, embeddings, frequency params, Temperature.log_t, or <=1D tensors."""
    if isinstance(mod, _NO_DECAY_MODULE_TYPES):
        return True
    if param_name in ("bias", "biases", "log_t", "b", "Fourier frequencies"):
        return True
    if param_name.endswith(".bias") or param_name.endswith(".biases"):
        return True
    return param.ndim <= 1


def _backbone_trainable_ids_for_regime(backbone: nn.Module, regime: str) -> set[int]:
    """Parameter object IDs of `backbone` that will train under `regime` (independent of current warmup freezing)."""
    if regime == "frozen":
        return set()
    freq_id = id(backbone.fourier_enc.b) if not backbone.fourier_enc.trainable else -1
    if regime == "all":
        return {id(p) for p in backbone.parameters() if id(p) != freq_id}
    if regime == "lower_frozen":
        enc = backbone.transformer_encoder
        lower = enc.n_layers // 2
        ids: set[int] = set()
        for i in range(lower, enc.n_layers):
            for m in (enc.atts[i], enc.ffs[i], enc.scales[2 * i], enc.scales[2 * i + 1]):
                for p in m.parameters():
                    ids.add(id(p))
        for p in enc.scales[-1].parameters():
            ids.add(id(p))
        ids.discard(freq_id)
        return ids
    raise ValueError(f"unknown regime {regime!r}")


def _split_module_decay(root: nn.Module, allowed_ids: set[int] | None, seen: set[int]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Collect deduplicated `(decay_params, no_decay_params)` under `root` restricted to `allowed_ids` when given."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, mod in root.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            pid = id(p)
            if pid in seen:
                continue
            if allowed_ids is not None and pid not in allowed_ids:
                continue
            seen.add(pid)
            if _is_no_decay_param(mod, pname, p):
                no_decay.append(p)
            else:
                decay.append(p)
    return decay, no_decay


def parameter_groups(model: PairModel, cfg: Config) -> list[dict]:
    """Proper AdamW parameter groups with zero weight decay on norms/biases/embeddings/temperature and bounded
    `FourierExtension` LR:
      - `pretrained_decay` / `pretrained_no_decay` (`lr_pretrained`; or `scratch_decay` / `scratch_no_decay` at
        `lr_scratch` when `backbone_init != 'dreams'`)
      - `fourier_ext_decay` / `fourier_ext_no_decay` (`lr_fourier_ext`, default 1e-4)
      - `new_decay` / `new_no_decay` (`lr_new`; includes ConditionTokens embeddings, FingerprintEncoder, and
        Temperature.log_t with weight_decay=0.0)
    Every parameter that trains under `cfg.regime` appears in exact 1 group (no duplicates or omissions)."""
    seen: set[int] = set()
    groups: list[dict] = []

    def _add(name: str, params: list[nn.Parameter], lr: float, wd: float) -> None:
        if params:
            groups.append({"name": name, "params": params, "lr": float(lr), "weight_decay": float(wd)})

    # 1. Backbone (pretrained DreaMS or from-scratch E4)
    bb = model.spectrum_encoder.backbone
    bb_allowed = _backbone_trainable_ids_for_regime(bb, cfg.regime)
    bb_decay, bb_no_decay = _split_module_decay(bb, bb_allowed, seen)
    if cfg.backbone_init == "dreams":
        _add("pretrained_decay", bb_decay, cfg.lr_pretrained, cfg.weight_decay)
        _add("pretrained_no_decay", bb_no_decay, cfg.lr_pretrained, 0.0)
    else:
        _add("scratch_decay", bb_decay, cfg.lr_scratch, cfg.weight_decay)
        _add("scratch_no_decay", bb_no_decay, cfg.lr_scratch, 0.0)

    # 2. FourierExtension (bounded LR so proj stops blowing up 14.3x over pretrained ff_fourier)
    if model.spectrum_encoder.fourier_ext is not None:
        fext = model.spectrum_encoder.fourier_ext
        fext_allowed = {id(p) for p in fext.parameters() if p.requires_grad or p is fext.proj.weight}
        fx_decay, fx_no_decay = _split_module_decay(fext, fext_allowed, seen)
        _add("fourier_ext_decay", fx_decay, cfg.lr_fourier_ext, cfg.weight_decay)
        _add("fourier_ext_no_decay", fx_no_decay, cfg.lr_fourier_ext, 0.0)

    # 3. New modules: ConditionTokens (all embeddings -> no_decay), StructureEncoder, and Temperature (if learnable)
    new_decay: list[nn.Parameter] = []
    new_no_decay: list[nn.Parameter] = []
    for mod_root, allowed in (
        (model.spectrum_encoder.tokens, None),
        (model.structure_encoder, None),
        (model.temperature, {id(p) for p in model.temperature.parameters() if p.requires_grad}),
    ):
        d_p, nd_p = _split_module_decay(mod_root, allowed, seen)
        new_decay.extend(d_p)
        new_no_decay.extend(nd_p)
    _add("new_decay", new_decay, cfg.lr_new, cfg.weight_decay)
    _add("new_no_decay", new_no_decay, cfg.lr_new, 0.0)

    # Guard invariant: every currently trainable parameter must appear in exact 1 group
    all_group_ids = [id(p) for g in groups for p in g["params"]]
    if len(all_group_ids) != len(set(all_group_ids)):
        raise RuntimeError("parameter_groups invariant violated: duplicate parameter across groups")
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    missing_trainable = trainable_ids - set(all_group_ids)
    if missing_trainable:
        raise RuntimeError(f"parameter_groups invariant violated: {len(missing_trainable)} trainable parameters missing from groups")
    return groups


def scratch_warmup_steps(cfg: Config, total_steps: int) -> int:
    """The from-scratch warm-up of the run: cfg.scratch_warmup_steps clamped to SCRATCH_WARMUP_MAX_SHARE of the steps
    (at least one), so a smoke-sized run still warms up; 0 for a DreaMS-initialised backbone."""
    if cfg.backbone_init == "dreams":
        return 0
    return max(1, min(cfg.scratch_warmup_steps, int(total_steps * SCRATCH_WARMUP_MAX_SHARE)))


def resolve_lr_warmup_steps(cfg: Config, steps_per_epoch: int, total_steps: int, curriculum_start: int | None = None) -> int:
    """Step-0 linear warm-up steps: explicit `cfg.lr_warmup_steps` when set, else `round(cfg.lr_warmup_epochs * steps_per_epoch)`,
    clamped so it finishes before the curriculum restart (or run end)."""
    if total_steps <= 1:
        return 0
    raw = int(cfg.lr_warmup_steps) if cfg.lr_warmup_steps is not None else int(round(cfg.lr_warmup_epochs * steps_per_epoch))
    limit = curriculum_start if (cfg.hard_negatives and curriculum_start is not None) else total_steps
    return max(0, min(raw, max(0, int(limit))))


def resolve_unfreeze_warmup_steps(cfg: Config, steps_per_epoch: int, unfreeze_step: int, total_steps: int) -> int:
    """Dedicated linear warm-up steps strictly for `pretrained_*` groups upon DreaMS backbone unfreeze."""
    if unfreeze_step <= 0 or cfg.backbone_init != "dreams" or cfg.regime == "frozen":
        return 0
    raw = int(cfg.unfreeze_warmup_steps) if cfg.unfreeze_warmup_steps is not None else int(round(cfg.unfreeze_warmup_epochs * steps_per_epoch))
    return max(0, min(raw, max(0, total_steps - unfreeze_step)))


def step_lr_multiplier(
    cfg: Config,
    step: int,
    total_steps: int,
    curriculum_start: int,
    curriculum_warmup: int,
    init_warmup: int = 0,
) -> float:
    """Run-level LR multiplier at `step` (step-0 linear warm-up -> cosine decay, with optional curriculum restart)."""
    if cfg.hard_negatives:
        return curriculum_restart(step, total_steps, curriculum_start, cfg.curriculum_lr_restart, curriculum_warmup, initial_warmup=init_warmup)
    return cosine_decay(step, total_steps, warmup=init_warmup)


def group_learning_rates(
    cfg: Config,
    step: int,
    lr_mult: float,
    scratch_warmup: int = 0,
    unfreeze_step: int = 0,
    unfreeze_warmup: int = 0,
    init_warmup: int = 0,
) -> dict[str, float]:
    """Per-group learning rate at `step`:
      - `new_*` & `fourier_ext_*`: base LR * `lr_mult` (smooth step-0 warm-up -> cosine decay / curriculum restart)
      - `pretrained_*`: `0.0` while frozen (`step < unfreeze_step`), then ramps smoothly over `unfreeze_warmup` steps
        upon backbone unfreeze before following `lr_mult`
      - `scratch_*` (E4): `lr_scratch` with its dedicated linear warm-up `scratch_warmup` (avoiding double-squaring
        with `init_warmup`)"""
    if unfreeze_step > 0 and step < unfreeze_step:
        pretrained_mult = 0.0
    elif unfreeze_step > 0 and unfreeze_warmup > 0:
        pretrained_mult = lr_mult * linear_warmup(step - unfreeze_step, unfreeze_warmup)
    else:
        pretrained_mult = lr_mult

    if scratch_warmup > 0:
        if init_warmup > 0 and step < init_warmup:
            w_init = linear_warmup(step, init_warmup)
            base_mult = min(1.0, lr_mult / w_init) if w_init > 0.0 else 0.0
        else:
            base_mult = lr_mult
        scratch_mult = base_mult * linear_warmup(step, scratch_warmup)
    else:
        scratch_mult = lr_mult

    lr_pre = cfg.lr_pretrained * pretrained_mult
    lr_scr = cfg.lr_scratch * scratch_mult
    lr_fx = cfg.lr_fourier_ext * lr_mult
    lr_new = cfg.lr_new * lr_mult
    return {
        "pretrained_decay": lr_pre,
        "pretrained_no_decay": lr_pre,
        "scratch_decay": lr_scr,
        "scratch_no_decay": lr_scr,
        "fourier_ext_decay": lr_fx,
        "fourier_ext_no_decay": lr_fx,
        "new_decay": lr_new,
        "new_no_decay": lr_new,
    }


def _clean_state_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


class ModelEMA:
    """Exponential Moving Average of PairModel weights, saving checkpoints with exact `strict=True` schema."""

    def __init__(self, model: PairModel, decay: float):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must lie strictly in (0, 1), not {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._buffer_keys: set[str] = {_clean_state_key(k) for k, _ in model.named_buffers()}
        self.shadow: dict[str, torch.Tensor] = {
            _clean_state_key(k): v.detach().clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: PairModel) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        req_grad = {_clean_state_key(k): p.requires_grad for k, p in model.named_parameters()}
        s_float: list[torch.Tensor] = []
        v_float: list[torch.Tensor] = []
        for raw_k, v in model.state_dict().items():
            k = _clean_state_key(raw_k)
            s = self.shadow[k]
            vd = v.detach()
            if k in self._buffer_keys or not vd.is_floating_point() or not req_grad.get(k, False):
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
    def apply_to(self, model: PairModel):
        """Temporarily copy EMA shadow weights into `model` in-place (preserves Parameter identity & torch.compile)."""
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

    def save(self, path, model: PairModel, config: dict, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.shadow.items()}
        ext = {**(extra or {}), "ema_decay": self.decay, "ema_updates": self.num_updates}
        if model.spectrum_encoder.fourier_ext is not None:
            fx_b = sd.get("spectrum_encoder.fourier_ext.b", model.spectrum_encoder.fourier_ext.b)
            fourier_periods = [float(1 / b) for b in fx_b[0].tolist()]
        else:
            fourier_periods = []
        payload = {
            "config": config,
            "backbone_args": model.backbone_args,
            "condition_mode": model.spectrum_encoder.condition_mode,
            "use_instrument_token": model.spectrum_encoder.tokens.use_instrument,
            "fourier_periods": fourier_periods,
            "structure_encoder": getattr(config, "structure_encoder", None) or config.get("structure_encoder", "fingerprint"),
            "intensity_transform": config.get("intensity_transform", "linear") if isinstance(config, dict) else getattr(config, "intensity_transform", "linear"),
            "state_dict": sd,
            "extra": ext,
        }
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def module_parameters(model: PairModel) -> dict[str, list[nn.Parameter]]:
    """Distinct parameter lists per named model component for observability."""
    def _uniq(mod: nn.Module | None) -> list[nn.Parameter]:
        if mod is None:
            return []
        return list({id(p): p for p in mod.parameters()}.values())

    return {
        "dreams": _uniq(model.spectrum_encoder.backbone),
        "fourier_ext": _uniq(model.spectrum_encoder.fourier_ext),
        "fp_encoder": _uniq(model.structure_encoder),
        "cond_tokens": _uniq(model.spectrum_encoder.tokens),
        "temperature": _uniq(model.temperature),
    }


def module_grad_norms(mod_params: dict[str, list[nn.Parameter]], device: torch.device) -> dict[str, torch.Tensor]:
    """Pre-clip L2 gradient norm per component as scalar float32 tensors on `device` (zero host sync)."""
    zero = torch.zeros((), dtype=torch.float32, device=device)
    out: dict[str, torch.Tensor] = {}
    for name, params in mod_params.items():
        grads = [p.grad.detach() for p in params if p.grad is not None]
        if not grads:
            out[name] = zero
        else:
            norms = torch._foreach_norm(grads)
            out[name] = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
    return out


def parameter_rms_norms(model: PairModel) -> dict[str, float]:
    """Parameter RMS norms per component plus explicit `fourier_ext_rms / ff_fourier_rms` blowup monitor."""
    mod_p = module_parameters(model)
    out: dict[str, float] = {}
    with torch.no_grad():
        for name, params in mod_p.items():
            fparams = [p.detach().float() for p in params if p.is_floating_point()]
            total_el = sum(p.numel() for p in fparams)
            if total_el == 0:
                out[name] = 0.0
            else:
                sq = sum(float((p * p).sum().item()) for p in fparams)
                out[name] = float(np.sqrt(sq / total_el))
        ff0_w = model.spectrum_encoder.backbone.ff_fourier.ff[0].weight.detach().float()
        ff_rms = float(torch.sqrt((ff0_w * ff0_w).mean()).item()) if ff0_w.numel() else 0.0
        if model.spectrum_encoder.fourier_ext is not None:
            fx_w = model.spectrum_encoder.fourier_ext.proj.weight.detach().float()
            fx_rms = float(torch.sqrt((fx_w * fx_w).mean()).item()) if fx_w.numel() else 0.0
        else:
            fx_rms = 0.0
        out["ff_fourier_rms"] = ff_rms
        out["fourier_ext_rms"] = fx_rms
        out["fourier_ext_to_ff_fourier_ratio"] = (fx_rms / ff_rms) if ff_rms > 0.0 else 0.0
    return out


def set_train_mode(model: PairModel, regime: str) -> None:
    """Train mode with DreaMS's dropouts, except that a frozen backbone runs in eval mode (deterministic features)."""
    model.train()
    if regime == "frozen":
        model.spectrum_encoder.backbone.eval()


def _prepare_step_cpu(
    mols: np.ndarray,
    rows: np.ndarray,
    is_sim: bool,
    step_idx: int,
    cfg: Config,
    data: Data,
    rng: np.random.Generator,
    rng_sim: np.random.Generator | None,
    curriculum: Curriculum,
    curriculum_sim: Curriculum,
    tier_b_fps: TierBFingerprints | None,
    n_tier_b: int,
    fast_data: bool,
    pin_memory: bool,
) -> tuple:
    """Prepare one training step's CPU tensors in exact sequential RNG order (shared by sync and prefetched loops)."""
    step_rng = rng_sim if is_sim else rng
    raw_adducts = torch.from_numpy(data.store.adduct[np.asarray(rows, dtype=np.int64)].copy())
    batch = data.store.batch(rows, cfg.condition_dropout, step_rng, cfg.energy_dropout, fast=fast_data)
    feats = data.structure_features(mols)
    negatives = None
    active = curriculum.active(step_idx)
    ef_delta = None
    tb_delta = None
    if active:
        t_draw = time.time()
        excluded = {data.molecules[m] for m in mols}
        if is_sim and data.near_duplicates:
            excluded |= {data.molecules[q] for m in mols for q in data.near_duplicates.get(int(m), ())}
        if data.exact_sampler is not None:
            excluded14 = {k[:14] for k in excluded}
            excluded14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols if data.exact_sampler.mol_ik14[int(m)]}
            exact_rows, rem_k, exact_keys, ec = data.exact_sampler.sample(
                mols,
                cfg.k_negatives,
                cfg.exact_pubchem_share,
                0.0 if is_sim else cfg.negative_library_share,
                step_rng,
                excluded14,
            )
            neg_rows = (curriculum_sim if is_sim else curriculum).sample(
                data.windows, mols, step_rng, data.pool.keys, excluded | exact_keys, rem_k
            )
            dt_draw = time.time() - t_draw
            parts = []
            if len(exact_rows):
                parts.append(data.exact_sampler.features(exact_rows))
            if len(neg_rows):
                parts.append(data.pool_features(neg_rows))
            ef_delta = {**ec, "unique_pool_a": int(len(neg_rows)), "sample_s": dt_draw}
        else:
            neg_rows, b_rows, c = draw_negatives(
                curriculum_sim if is_sim else curriculum, data.windows, mols, step_rng, data.pool.keys, excluded,
                data.tier_b if not is_sim else None, data.masses[mols], n_tier_b if not is_sim else 0, cfg.ppm,
            )
            dt_draw = time.time() - t_draw
            parts = [data.pool_features(neg_rows)] if len(neg_rows) else []
            if c is not None:
                n_b_feat = 0
                if len(b_rows):
                    parts.append(tier_b_fps.features(b_rows))
                    n_b_feat = len(parts[-1])
                tb_delta = {**c, "sample_s": dt_draw, "negatives_tier_a": len(neg_rows), "negatives_tier_b": n_b_feat}
        if parts:
            negatives = parts[0] if len(parts) == 1 else torch.cat(parts)

    ignore = near_duplicate_mask(mols, data.near_duplicates) if is_sim else None
    n_ignored_step = 0
    ignore_t = None
    if ignore is not None:
        if bool(np.diagonal(ignore).any()):
            raise ValueError("a positive pair cannot be ignored")
        n_ignored_step = int(ignore.sum()) // 2
        ignore_t = torch.from_numpy(ignore)

    if pin_memory:
        batch = batch.pin_memory()
        raw_adducts = raw_adducts.pin_memory()
        feats = feats.pin_memory()
        if negatives is not None:
            negatives = negatives.pin_memory()
        if ignore_t is not None:
            ignore_t = ignore_t.pin_memory()

    return (is_sim, active, batch, raw_adducts, feats, negatives, ignore_t, n_ignored_step, ef_delta, tb_delta)


class _BatchPrefetcher:
    """Single-thread background producer (`queue.Queue(maxsize=2)`) overlapping CPU batch/negative preparation and
    pinned-memory staging with GPU compute while preserving 100% deterministic sequential RNG order."""

    def __init__(self, batch_iter, start_step: int, steps_limit: int, prepare_fn, maxsize: int = 2):
        self._batch_iter = batch_iter
        self._start_step = int(start_step)
        self._steps_limit = int(steps_limit)
        self._prepare_fn = prepare_fn
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ranker-prefetch", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            for b, (mols, rows, is_sim) in enumerate(self._batch_iter):
                if b >= self._steps_limit or self._stop.is_set():
                    break
                payload = self._prepare_fn(mols, rows, is_sim, self._start_step + b)
                if not self._put(("ok", b, payload)):
                    return
            self._put(("done", None, None))
        except BaseException as exc:
            self._put(("err", None, exc))

    def __iter__(self):
        try:
            while True:
                kind, b, payload = self._q.get()
                if kind == "ok":
                    yield b, payload
                elif kind == "done":
                    break
                else:
                    raise payload
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


def train(cfg: Config, log=None, on_epoch=None) -> dict:
    """`on_epoch`, when given, is called after each epoch's checkpoints and record are written (the Modal app commits
    the volume there, so a run that is cut short keeps them)."""
    run = cfg.name()
    n_tier_b = cfg.tier_b_negatives()  # validates the tier-B fields before anything is loaded
    if cfg.intensity_transform not in INTENSITY_TRANSFORMS:
        raise ValueError(f"unknown intensity_transform {cfg.intensity_transform!r}; choose from {INTENSITY_TRANSFORMS}")
    if cfg.val_mode not in VAL_MODES:
        raise ValueError(f"unknown val_mode {cfg.val_mode!r}; choose from {VAL_MODES}")
    if cfg.selection_source not in SELECTION_SOURCES:
        raise ValueError(f"unknown selection_source {cfg.selection_source!r}; choose from {SELECTION_SOURCES}")
    if cfg.selection_source == "exact_formula_panel" and not cfg.val_exact_formula_panel:
        raise ValueError("selection_source='exact_formula_panel' requires val_exact_formula_panel")
    if not 0.0 <= cfg.ema_decay < 1.0:
        raise ValueError(f"ema_decay must lie in [0, 1), not {cfg.ema_decay}")
    if cfg.validate_ema and cfg.ema_decay <= 0.0:
        raise ValueError("validate_ema=True requires ema_decay > 0.0")
    if cfg.keep_last_k < 0:
        raise ValueError(f"keep_last_k must be >= 0, not {cfg.keep_last_k}")
    if cfg.warmup_epochs < 0:
        raise ValueError(f"warmup_epochs must be >= 0, not {cfg.warmup_epochs}")
    if cfg.lr_warmup_epochs < 0.0:
        raise ValueError(f"lr_warmup_epochs must be >= 0, not {cfg.lr_warmup_epochs}")
    if cfg.unfreeze_warmup_epochs < 0.0:
        raise ValueError(f"unfreeze_warmup_epochs must be >= 0, not {cfg.unfreeze_warmup_epochs}")
    if cfg.lr_warmup_steps is not None and cfg.lr_warmup_steps < 0:
        raise ValueError(f"lr_warmup_steps must be >= 0, not {cfg.lr_warmup_steps}")
    if cfg.unfreeze_warmup_steps is not None and cfg.unfreeze_warmup_steps < 0:
        raise ValueError(f"unfreeze_warmup_steps must be >= 0, not {cfg.unfreeze_warmup_steps}")
    if not 0.0 <= cfg.exact_pubchem_share <= 1.0:
        raise ValueError(f"exact_pubchem_share must lie in [0, 1], not {cfg.exact_pubchem_share}")
    if cfg.exact_formula_negatives:
        if not cfg.hard_negatives:
            raise ValueError("exact_formula_negatives requires hard_negatives")
        if n_tier_b > 0:
            raise ValueError("exact_formula_negatives cannot be combined with negative_pool_tiers='AB'")
    ckpt_dir = Path(cfg.checkpoints_dir) / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    metrics_jsonl = ckpt_dir / "metrics.jsonl"
    metrics_jsonl.write_text("")
    log = log or make_log(ckpt_dir / "train.log")

    def _write_jsonl(payload: dict) -> None:
        with open(metrics_jsonl, "a") as mf:
            mf.write(json.dumps(_json_safe(payload), allow_nan=False, default=str) + "\n")

    timer = Timer()
    device = resolve_device(cfg.device)
    fast_opts = cfg.resolved_fast_options(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = fast_opts["use_tf32"]
        torch.backends.cudnn.allow_tf32 = fast_opts["use_tf32"]
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    log(f"run {run}: preset {cfg.preset}, regime {cfg.regime}, structure encoder {cfg.structure_encoder}, backbone {cfg.backbone_init}, "
        f"intensity {cfg.intensity_transform}, hard negatives {cfg.hard_negatives}"
        + (f" (exact-formula, pubchem_share={cfg.exact_pubchem_share}, k={cfg.k_negatives}, share={cfg.curriculum_final_share})" if cfg.exact_formula_negatives else "")
        + (f" ({n_tier_b} of {cfg.k_negatives} from tier B)" if n_tier_b else "")
        + f", val_mode {cfg.val_mode}, ema_decay {cfg.ema_decay}, condition dropout {cfg.condition_dropout} (energy {cfg.energy_dropout}), "
        f"instrument token {cfg.use_instrument_token}, temperature {cfg.temperature} (learn={cfg.learn_temperature}), device {device}")
    if cfg.condition_dropout > 0.0 and not cfg.use_instrument_token:
        log(f"WARNING: condition_dropout={cfg.condition_dropout} with use_instrument_token=False drops adduct labels during training "
            "even though 0 / 26,839 evaluation spectra have an unknown adduct (default is 0.0)")
    log(f"fast_path options: {fast_opts}")

    t0 = time.time()
    data = Data(cfg, log)
    timer.stage("data", t0)

    t0 = time.time()
    model = build_model(cfg.dreams_checkpoint, cfg.structure_encoder, cfg.backbone_init, tuple(cfg.fourier_periods), cfg.condition_mode,
                        cfg.temperature, cfg.learn_temperature, cfg.backbone_args_override, log, cfg.mixed_precision, cfg.use_instrument_token).to(device)
    model.configure_fast_path(
        sparse_front_end=fast_opts["sparse_front_end"],
        sparse_ff_tail=fast_opts["sparse_ff_tail"],
        ff_fourier_bf16=fast_opts["ff_fourier_bf16"],
        use_sdpa=fast_opts["use_sdpa"],
        sdpa_align_bias=fast_opts["sdpa_align_bias"],
        compile_model=fast_opts["compile_model"],
    )
    warmup_epochs = cfg.warmup_epochs if cfg.regime != "frozen" and cfg.backbone_init == "dreams" else 0
    regime_now = "frozen" if warmup_epochs else cfg.regime
    counts = apply_regime(model.spectrum_encoder, regime_now)
    log(f"regime {regime_now} ({'warm-up' if warmup_epochs else 'from the start'}): {counts}")
    groups = parameter_groups(model, cfg)
    log("learning-rate groups: " + ", ".join(
        f"{g['name']} lr={g['lr']:g} wd={g['weight_decay']:g} ({sum(p.numel() for p in g['params']):,} params)"
        for g in groups
    ))
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=fast_opts["fused_adamw"])
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None
    mod_params = module_parameters(model)
    tracked_aid_vec = torch.tensor([ADDUCT_VOCAB.index(a) for a in TRACKED_ADDUCTS], dtype=torch.long, device=device).unsqueeze(1)
    ext_aid_vec = (
        torch.tensor([ADDUCT_VOCAB.index(a) for a in EXTENDED_ADDUCTS], dtype=torch.long, device=device).unsqueeze(1)
        if cfg.track_extended_adducts
        else None
    )
    n_lib = data.n_library_train  # the library's training molecules come first; the simulated ones follow (none: n_lib == n_train)
    sampler = MoleculeSampler(
        data.rows[:n_lib], cfg.batch_size, rng, data.masses[:n_lib], data.synthetic[:n_lib], cfg.synthetic_cap,
        cfg.batch_mode, row_sampling=data.lib_row_sampling,
    )
    log(f"epoch: {sampler.n_epoch:,} molecules of {n_lib:,} ({sampler.n_synthetic_kept:,} enveda-180 of {int(data.synthetic[:n_lib].sum()):,}, "
        f"cap {cfg.synthetic_cap:.0%}); batches {cfg.batch_mode}")
    sim_sampler, rng_sim = None, None
    if data.n_train > n_lib:
        if not 0.0 < cfg.simulated_cap < 1.0:
            raise ValueError(f"simulated_cap must lie strictly between 0 and 1, not {cfg.simulated_cap}")
        rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
        n_sim_epoch = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
        if cfg.simulated_groups:
            sim_sampler = FormulaGroupSampler(
                data.rows[n_lib:data.n_train], cfg.batch_size, rng_sim, data.masses[n_lib:data.n_train], n_sim_epoch,
                data.sim_formulas, data.sim_pubchem_only, cfg.simulated_groups, row_sampling=data.sim_row_sampling,
            )
            log(f"isomer batches: {sim_sampler.counts()}")
        else:
            sim_sampler = SubsetSampler(
                data.rows[n_lib:data.n_train], cfg.batch_size, rng_sim, data.masses[n_lib:data.n_train], n_sim_epoch,
                cfg.batch_mode, row_sampling=data.sim_row_sampling,
            )
        log(f"epoch, simulated: {sim_sampler.n_epoch:,} molecules of {data.n_train - n_lib:,} in {sim_sampler.batches_per_epoch()} batches of their own "
            f"(cap {cfg.simulated_cap:.0%} of the epoch's molecules), spread among the library's {sampler.batches_per_epoch()}")
    steps_per_epoch = min(sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0), cfg.max_steps_per_epoch or 10**9)
    total_steps = steps_per_epoch * cfg.epochs
    curriculum = Curriculum(cfg.k_negatives if cfg.hard_negatives else 0, cfg.curriculum_final_share, total_steps, cfg.negative_library_share)
    # a simulated positive's hard negatives come from its window's other (non-library) molecules, the kind it is itself:
    # a library molecule is never a simulated spectrum's positive (a window short of them falls back, as the library's does)
    curriculum_sim = Curriculum(curriculum.k, cfg.curriculum_final_share, total_steps, 0.0)
    use_amp = amp_enabled(cfg.mixed_precision, device)
    curriculum_warmup = min(cfg.curriculum_warmup_steps, max(1, (total_steps - curriculum.start_step) // 2)) if cfg.hard_negatives else 0
    scratch_warmup = scratch_warmup_steps(cfg, total_steps)
    init_warmup = resolve_lr_warmup_steps(cfg, steps_per_epoch, total_steps, curriculum.start_step if cfg.hard_negatives else None)
    unfreeze_step = warmup_epochs * steps_per_epoch if warmup_epochs else 0
    unfreeze_warmup = resolve_unfreeze_warmup_steps(cfg, steps_per_epoch, unfreeze_step, total_steps)
    timer.stage("model", t0)
    log(f"{steps_per_epoch} steps per epoch, {total_steps} in all; step-0 LR warm-up {init_warmup} steps"
        + (f", DreaMS unfreeze at step {unfreeze_step} with {unfreeze_warmup}-step pretrained warm-up" if unfreeze_step else "")
        + f"; curriculum from step {curriculum.start_step if cfg.hard_negatives else 'never'}"
        + (f" with the learning rate restarted at {cfg.curriculum_lr_restart:g} of peak after a {curriculum_warmup}-step warm-up" if cfg.hard_negatives else "")
        + (f"; the from-scratch backbone warms up linearly over {scratch_warmup} steps" if scratch_warmup else "")
        + f"; bf16 autocast {use_amp}; {timer.elapsed()} s so far")
    schedule = {
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "lr_warmup_steps": init_warmup,
        "unfreeze_step": unfreeze_step,
        "unfreeze_warmup_steps": unfreeze_warmup,
        "curriculum_start_step": curriculum.start_step if cfg.hard_negatives else None,
        "curriculum_warmup_steps": curriculum_warmup,
        "scratch_warmup_steps": scratch_warmup,
        "lr": {g["name"]: g["lr"] for g in groups},
        "weight_decay": {g["name"]: g["weight_decay"] for g in groups},
    }

    record = {"run": run, "config": asdict(cfg), "fast_path": fast_opts, "hardware": hardware(device), "backbone": {k: model.backbone_args.get(k) for k in ("d_model", "n_layers", "n_heads", "d_fourier", "d_peak")},
              "data": {"train_molecules": data.n_train, "val_molecules": data.n_val, "spectra": data.store.n, "pool_rows": data.pool.n, **data.source_counts,
                       "epoch_molecules": sampler.n_epoch, "epoch_enveda180_molecules": sampler.n_synthetic_kept},
              "regime_counts": counts, "schedule": schedule, "metrics_jsonl": str(metrics_jsonl), "epochs": [], "best": None, "stages_s": timer.stages}
    if sim_sampler is not None:  # only with simulated spectra, so the default path's record is unchanged
        record["data"].update({"epoch_simulated_molecules": sim_sampler.n_epoch, "epoch_library_batches": sampler.batches_per_epoch(),
                               "epoch_simulated_batches": sim_sampler.batches_per_epoch()})
        if isinstance(sim_sampler, FormulaGroupSampler):
            record["data"]["isomer_batches"] = sim_sampler.counts()
    best_mrr, best_epoch, bad_epochs, step = -1.0, -1, 0, 0
    best_ema_mrr, best_ema_epoch = -1.0, -1
    # with the curriculum, best.pt is chosen among the epochs after it has started: until then the best epoch so far is
    # kept as an interim best.pt and the selection restarts (best, patience) at the first epoch that ran a hard negative
    selection_open, selected_from = not cfg.hard_negatives, 1
    lr_mult = 1.0
    curriculum_saved_epochs: set[int] = set()
    recent_epoch_ckpts: list[tuple[int, Path]] = []
    tier_b_fps = TierBFingerprints(data.tier_b, cfg.negative_tier_b_processes) if data.tier_b is not None else None
    if tier_b_fps is not None:
        record["negatives"] = {"path": "on_the_fly", "tier_b_per_positive": n_tier_b, "tier_a_per_positive": cfg.k_negatives - n_tier_b,
                               "processes": cfg.negative_tier_b_processes}
    non_blocking = device.type == "cuda" and fast_opts["prefetch_batches"]
    pin_mem = device.type == "cuda" and fast_opts["prefetch_batches"]
    defer_sync = fast_opts["defer_loss_sync"]
    fast_data = fast_opts["fast_data"]

    for epoch in range(cfg.epochs):
        if warmup_epochs and epoch == warmup_epochs:
            counts = apply_regime(model.spectrum_encoder, cfg.regime)
            log(f"warm-up over: regime {cfg.regime}: {counts}")
            record["regime_counts_after_warmup"] = counts
        set_train_mode(model, "frozen" if (warmup_epochs and epoch < warmup_epochs) else cfg.regime)
        t_epoch, losses, n_neg = time.time(), [], 0
        s2t_losses: list[float] = []
        t2s_losses: list[float] = []
        grad_norms_total: list[float] = []
        clipped_flags: list[float] = []
        mod_grad_norms_hist: dict[str, list[float]] = {m: [] for m in OBSERVABILITY_MODULES}
        u2w_hist: dict[str, list[float]] = {m: [] for m in OBSERVABILITY_MODULES}
        sim_losses = []  # the simulated batches' losses (also in `losses`)
        pending_losses: list[torch.Tensor] = []
        pending_s2t: list[torch.Tensor] = []
        pending_t2s: list[torch.Tensor] = []
        pending_gnorm: list[torch.Tensor] = []
        pending_clip: list[torch.Tensor] = []
        pending_mod_gnorm: dict[str, list[torch.Tensor]] = {m: [] for m in OBSERVABILITY_MODULES}
        pending_u2w: dict[str, list[torch.Tensor]] = {m: [] for m in OBSERVABILITY_MODULES}
        pending_is_sim: list[bool] = []
        adduct_loss_sum = torch.zeros(len(TRACKED_ADDUCTS), dtype=torch.float64, device=device)
        adduct_loss_cnt = torch.zeros(len(TRACKED_ADDUCTS), dtype=torch.float64, device=device)
        ext_adduct_loss_sum = torch.zeros(len(EXTENDED_ADDUCTS), dtype=torch.float64, device=device) if ext_aid_vec is not None else None
        ext_adduct_loss_cnt = torch.zeros(len(EXTENDED_ADDUCTS), dtype=torch.float64, device=device) if ext_aid_vec is not None else None
        n_ignored = 0  # near-duplicate pairs not counted as negatives
        tb = {"molecules": 0, "drawn": 0, "windows_without_tier_b": 0, "short": 0, "excluded": 0, "negatives_tier_a": 0, "negatives_tier_b": 0,
              "curriculum_steps": 0, "curriculum_s": 0.0, "sample_s": 0.0}
        ef = {"molecules": 0, "with_exact": 0, "asked": 0, "exact_lib": 0, "exact_ann_nonlib": 0, "exact_pub": 0,
              "fallback_asked": 0, "unique_exact": 0, "unique_pool_a": 0, "curriculum_steps": 0,
              "curriculum_s": 0.0, "sample_s": 0.0, "self_hits": 0}

        def _flush_pending_losses() -> None:
            if pending_losses:
                vals = torch.stack(pending_losses).detach().cpu().tolist()
                s2t_v = torch.stack(pending_s2t).detach().cpu().tolist()
                t2s_v = torch.stack(pending_t2s).detach().cpu().tolist()
                gn_v = torch.stack(pending_gnorm).detach().cpu().tolist()
                cl_v = torch.stack(pending_clip).detach().cpu().tolist()
                for v, s2, t2, gn, cl, sim_flag in zip(vals, s2t_v, t2s_v, gn_v, cl_v, pending_is_sim):
                    losses.append(float(v))
                    s2t_losses.append(float(s2))
                    t2s_losses.append(float(t2))
                    grad_norms_total.append(float(gn))
                    clipped_flags.append(float(cl))
                    if sim_flag:
                        sim_losses.append(float(v))
                for m_name in OBSERVABILITY_MODULES:
                    mg_v = torch.stack(pending_mod_gnorm[m_name]).detach().cpu().tolist()
                    mod_grad_norms_hist[m_name].extend(float(x) for x in mg_v)
                    pending_mod_gnorm[m_name].clear()
                pending_losses.clear()
                pending_s2t.clear()
                pending_t2s.clear()
                pending_gnorm.clear()
                pending_clip.clear()
                pending_is_sim.clear()
            for m_name in OBSERVABILITY_MODULES:
                if pending_u2w[m_name]:
                    u_v = torch.stack(pending_u2w[m_name]).detach().cpu().tolist()
                    u2w_hist[m_name].extend(float(x) for x in u_v)
                    pending_u2w[m_name].clear()

        def _prep(mols, rows, is_sim, step_idx):
            return _prepare_step_cpu(
                mols, rows, is_sim, step_idx, cfg, data, rng, rng_sim,
                curriculum, curriculum_sim, tier_b_fps, n_tier_b, fast_data, pin_mem,
            )

        raw_iter = epoch_batches(sampler, sim_sampler, n_lib)
        epoch_start_step = step
        if fast_opts["prefetch_batches"]:
            step_iter = _BatchPrefetcher(raw_iter, epoch_start_step, steps_per_epoch, _prep, maxsize=2)
        else:
            def _sync_iter():
                for b_i, (mols, rows, is_sim) in enumerate(raw_iter):
                    if b_i >= steps_per_epoch:
                        break
                    yield b_i, _prep(mols, rows, is_sim, epoch_start_step + b_i)
            step_iter = _sync_iter()

        for b, (is_sim, active, batch_cpu, raw_adducts_cpu, feats_cpu, negatives_cpu, ignore_cpu, n_ignored_step, ef_delta, tb_delta) in step_iter:
            t_step = time.time()
            lr_mult = step_lr_multiplier(cfg, step, total_steps, curriculum.start_step, curriculum_warmup, init_warmup)
            rates = group_learning_rates(
                cfg, step, lr_mult, scratch_warmup,
                unfreeze_step=unfreeze_step, unfreeze_warmup=unfreeze_warmup, init_warmup=init_warmup,
            )
            for g in opt.param_groups:
                g["lr"] = rates[g["name"]]
            batch = batch_cpu.to(device, non_blocking=non_blocking)
            raw_adducts = raw_adducts_cpu.to(device, non_blocking=non_blocking)
            feats = feats_cpu.to(device, non_blocking=non_blocking)
            negatives = negatives_cpu.to(device, non_blocking=non_blocking) if negatives_cpu is not None else None
            if negatives is not None:
                n_neg += len(negatives)
            if ef_delta is not None:
                for key in ("molecules", "with_exact", "asked", "exact_lib", "exact_ann_nonlib", "exact_pub", "fallback_asked", "unique_exact", "self_hits", "unique_pool_a", "sample_s"):
                    ef[key] += ef_delta[key]
            if tb_delta is not None:
                for key in ("molecules", "drawn", "windows_without_tier_b", "short", "excluded", "sample_s", "negatives_tier_a", "negatives_tier_b"):
                    tb[key] += tb_delta[key]
            with model.autocast(device):  # the m/z front end stays float32 inside (SpectrumEncoder.front_end)
                spec = model.encode_spectra(batch)
                struct = model.encode_structures(feats)
                neg = model.encode_structures(negatives) if negatives is not None else None
            # the logits outside autocast: the encoders return float32 unit vectors, and a bf16 matmul would quantise
            # cosines near 0.9 by about 0.002 (0.05 in logits at T = 0.05), the size of the gaps between isomers
            ignore = None
            if ignore_cpu is not None:
                n_ignored += n_ignored_step
                ignore = ignore_cpu.to(device, non_blocking=non_blocking)
            loss, loss_details = info_nce(spec, struct, model.temperature(), neg, ignore, check_diagonal=False, return_details=True)
            # Vectorized, branchless per-adduct training loss accumulation on device (zero GPU->CPU sync!)
            ad_mask = (raw_adducts.unsqueeze(0) == tracked_aid_vec).to(torch.float64)
            per_s_f64 = loss_details["per_sample"].to(torch.float64)
            adduct_loss_sum.add_(ad_mask @ per_s_f64)
            adduct_loss_cnt.add_(ad_mask.sum(dim=1))
            if ext_aid_vec is not None and ext_adduct_loss_sum is not None and ext_adduct_loss_cnt is not None:
                ext_mask = (raw_adducts.unsqueeze(0) == ext_aid_vec).to(torch.float64)
                ext_adduct_loss_sum.add_(ext_mask @ per_s_f64)
                ext_adduct_loss_cnt.add_(ext_mask.sum(dim=1))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            m_gnorms = module_grad_norms(mod_params, device)
            grad_params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
            if cfg.grad_clip and grad_params:
                total_gnorm = torch.nn.utils.clip_grad_norm_(grad_params, cfg.grad_clip).detach().float().to(device)
                was_clipped = (total_gnorm > float(cfg.grad_clip)).to(torch.float32)
            else:
                if grad_params:
                    total_gnorm = torch.linalg.vector_norm(torch.stack([n.float() for n in torch._foreach_norm([p.grad.detach() for p in grad_params])]))
                else:
                    total_gnorm = torch.zeros((), dtype=torch.float32, device=device)
                was_clipped = torch.zeros((), dtype=torch.float32, device=device)

            measure_u2w = (steps_per_epoch <= 50) or (b == 0) or (cfg.log_every and (b + 1) % cfg.log_every == 0) or (b + 1 == steps_per_epoch)
            prev_snap = None
            if measure_u2w and grad_params:
                prev_snap = {
                    id(p): (p.detach().clone() if p.dtype == torch.float32 else p.detach().float().clone())
                    for p in grad_params
                }
            opt.step()
            if prev_snap is not None:
                with torch.no_grad():
                    for m_name, plist in mod_params.items():
                        active_p = [p for p in plist if id(p) in prev_snap]
                        if not active_p:
                            continue
                        old_list = [prev_snap[id(p)] for p in active_p]
                        cur_list = [p.detach() if p.dtype == torch.float32 else p.detach().float() for p in active_p]
                        diff_list = torch._foreach_sub(cur_list, old_list)
                        d_n = torch.linalg.vector_norm(torch.stack([n.float() for n in torch._foreach_norm(diff_list)]))
                        w_n = torch.linalg.vector_norm(torch.stack([n.float() for n in torch._foreach_norm(old_list)]))
                        a_n = torch.linalg.vector_norm(torch.stack([n.float() for n in torch._foreach_norm(cur_list)]))
                        has_den = (w_n > 1e-12) | (a_n > 1e-12)
                        denom = torch.where(w_n > 1e-12, w_n, torch.where(a_n > 1e-12, a_n, torch.ones_like(w_n)))
                        ratio_t = torch.where(has_den, d_n / denom, torch.zeros_like(d_n))
                        if defer_sync:
                            pending_u2w[m_name].append(ratio_t)
                        else:
                            u2w_hist[m_name].append(float(ratio_t.item()))
                del prev_snap
            if ema is not None:
                ema.update(model)

            if defer_sync:
                pending_losses.append(loss.detach().float())
                pending_s2t.append(loss_details["s2t"].float())
                pending_t2s.append(loss_details["t2s"].float())
                pending_gnorm.append(total_gnorm)
                pending_clip.append(was_clipped)
                for m_name in OBSERVABILITY_MODULES:
                    pending_mod_gnorm[m_name].append(m_gnorms[m_name])
                pending_is_sim.append(is_sim)
            else:
                v = float(loss.item())
                losses.append(v)
                s2t_losses.append(float(loss_details["s2t"].item()))
                t2s_losses.append(float(loss_details["t2s"].item()))
                grad_norms_total.append(float(total_gnorm.item()))
                clipped_flags.append(float(was_clipped.item()))
                for m_name in OBSERVABILITY_MODULES:
                    mod_grad_norms_hist[m_name].append(float(m_gnorms[m_name].item()))
                if is_sim:
                    sim_losses.append(v)
            step += 1
            if active:
                tb["curriculum_steps"] += 1
                tb["curriculum_s"] += time.time() - t_step
                if data.exact_sampler is not None:
                    ef["curriculum_steps"] += 1
                    ef["curriculum_s"] += time.time() - t_step
            if cfg.log_every and (b + 1) % cfg.log_every == 0:
                _flush_pending_losses()
                win = cfg.log_every
                mean_l = float(np.mean(losses[-win:]))
                mean_s2t = float(np.mean(s2t_losses[-win:]))
                mean_t2s = float(np.mean(t2s_losses[-win:]))
                mean_gn = float(np.mean(grad_norms_total[-win:]))
                clip_r = float(np.mean(clipped_flags[-win:]))
                log(f"epoch {epoch + 1} step {b + 1}/{steps_per_epoch} loss {mean_l:.4f} (s2t {mean_s2t:.4f} t2s {mean_t2s:.4f}) "
                    f"gnorm {mean_gn:.3f} clip {clip_r:.0%} lr x{lr_mult:.3f} ({(time.time() - t_epoch) / (b + 1):.2f} s/step)")
                _write_jsonl({
                    "event": "step",
                    "epoch": epoch + 1,
                    "step": step,
                    "step_in_epoch": b + 1,
                    "loss": mean_l,
                    "loss_s2t": mean_s2t,
                    "loss_t2s": mean_t2s,
                    "grad_norm_mean": mean_gn,
                    "clip_rate": clip_r,
                    "lr_mult": lr_mult,
                    "lr": {g["name"]: g["lr"] for g in opt.param_groups},
                })
        _flush_pending_losses()
        train_s = timer.stage("train", t_epoch)

        # Epoch observability summary
        ad_sum_cpu = adduct_loss_sum.detach().cpu().tolist()
        ad_cnt_cpu = adduct_loss_cnt.detach().cpu().tolist()
        loss_by_adduct = {
            ad: {"loss": (float(s / c) if c > 0 else None), "n": int(round(c))}
            for ad, s, c in zip(TRACKED_ADDUCTS, ad_sum_cpu, ad_cnt_cpu)
        }
        loss_by_adduct_ext = None
        if ext_adduct_loss_sum is not None and ext_adduct_loss_cnt is not None:
            es_cpu = ext_adduct_loss_sum.detach().cpu().tolist()
            ec_cpu = ext_adduct_loss_cnt.detach().cpu().tolist()
            loss_by_adduct_ext = {
                ad: {"loss": (float(s / c) if c > 0 else None), "n": int(round(c))}
                for ad, s, c in zip(EXTENDED_ADDUCTS, es_cpu, ec_cpu)
            }
        param_rms = parameter_rms_norms(model)
        obs = {
            "loss_s2t": float(np.mean(s2t_losses)) if s2t_losses else None,
            "loss_t2s": float(np.mean(t2s_losses)) if t2s_losses else None,
            "loss_by_adduct": loss_by_adduct,
            **({"loss_by_adduct_extended": loss_by_adduct_ext} if loss_by_adduct_ext is not None else {}),
            "grad_norm_total": {
                "mean": float(np.mean(grad_norms_total)) if grad_norms_total else 0.0,
                "max": float(np.max(grad_norms_total)) if grad_norms_total else 0.0,
                "p95": float(np.percentile(grad_norms_total, 95)) if grad_norms_total else 0.0,
            },
            "clip_rate": float(np.mean(clipped_flags)) if clipped_flags else 0.0,
            "grad_norm_by_module": {
                m_name: {
                    "mean": float(np.mean(vals)) if vals else 0.0,
                    "max": float(np.max(vals)) if vals else 0.0,
                }
                for m_name, vals in mod_grad_norms_hist.items()
            },
            "param_rms": param_rms,
            "update_to_weight_ratio": {
                m_name: {
                    "mean": float(np.mean(vals)) if vals else 0.0,
                    "max": float(np.max(vals)) if vals else 0.0,
                }
                for m_name, vals in u2w_hist.items()
            },
        }
        ad_loss_str = " ".join(f"{a}={d['loss']:.4f}(n={d['n']})" for a, d in loss_by_adduct.items() if d["n"] > 0)
        mod_gn_str = " ".join(f"{m}={obs['grad_norm_by_module'][m]['mean']:.3f}" for m in OBSERVABILITY_MODULES)
        u2w_str = " ".join(f"{m}={obs['update_to_weight_ratio'][m]['mean']:.2e}" for m in OBSERVABILITY_MODULES)
        log(f"epoch {epoch + 1} obs: s2t {obs['loss_s2t'] or 0.0:.4f} t2s {obs['loss_t2s'] or 0.0:.4f}; "
            f"gnorm total={obs['grad_norm_total']['mean']:.3f} (max {obs['grad_norm_total']['max']:.3f}, clip {obs['clip_rate']:.1%}) [{mod_gn_str}]; "
            f"rms fourier_ext/ff_fourier={param_rms['fourier_ext_to_ff_fourier_ratio']:.3f} "
            f"(fx={param_rms['fourier_ext_rms']:.4f}, ff={param_rms['ff_fourier_rms']:.4f}); u2w [{u2w_str}]"
            + (f"; train_adduct [{ad_loss_str}]" if ad_loss_str else ""))
        if param_rms["fourier_ext_to_ff_fourier_ratio"] > 3.0:
            log(f"WARNING: fourier_ext_rms / ff_fourier_rms = {param_rms['fourier_ext_to_ff_fourier_ratio']:.2f}x (> 3.0x) at epoch {epoch + 1}!")

        t_val = time.time()
        val = validate(
            model, data, np.random.default_rng(cfg.seed + 1000 + epoch), device,
            val_mode=cfg.val_mode, track_extended_adducts=cfg.track_extended_adducts,
        )
        val_ema = None
        if ema is not None and cfg.validate_ema:
            with ema.apply_to(model):
                val_ema = validate(
                    model, data, np.random.default_rng(cfg.seed + 1000 + epoch), device,
                    val_mode=cfg.val_mode, track_extended_adducts=cfg.track_extended_adducts,
                )
        val_s = timer.stage("validate", t_val)
        entry = {"epoch": epoch + 1, "steps": step, "loss": float(np.mean(losses)) if losses else None, "val": val, "negatives_used": n_neg,
                 "temperature": model.temperature.value, "lr_mult": lr_mult, "lr": {g["name"]: g["lr"] for g in opt.param_groups},  # the rates at the epoch's last step
                 "observability": obs,
                 "train_s": round(train_s, 1), "val_s": round(val_s, 1)}
        if val_ema is not None:
            entry["val_ema"] = val_ema
        if sim_sampler is not None:  # only with simulated spectra, so the default path's record is unchanged
            n_lib_steps = len(losses) - len(sim_losses)
            entry.update({"loss_library": float((np.sum(losses) - np.sum(sim_losses)) / n_lib_steps) if n_lib_steps else None,
                          "loss_simulated": float(np.mean(sim_losses)) if sim_losses else None, "simulated_steps": len(sim_losses)})
            if data.near_duplicates:
                entry["near_duplicate_pairs_ignored"] = n_ignored
            shown = {k: "none" if entry[k] is None else f"{entry[k]:.4f}" for k in ("loss_library", "loss_simulated")}  # an epoch cut short can lack a kind
            log(f"epoch {epoch + 1}: loss on the library's batches {shown['loss_library']}, on the simulated batches {shown['loss_simulated']} ({len(sim_losses)} of {len(losses)} steps)")
        if tier_b_fps is not None and tb["curriculum_steps"]:  # only with tier-B negatives, so the default path's record is unchanged
            entry["tier_b"] = {**tb, "curriculum_s": round(tb["curriculum_s"], 1), "sample_s": round(tb["sample_s"], 2), "k": cfg.k_negatives,
                               "share_of_k": tb["drawn"] / (cfg.k_negatives * tb["molecules"]) if tb["molecules"] else 0.0,
                               "curriculum_step_s": tb["curriculum_s"] / tb["curriculum_steps"], "fingerprints": tier_b_fps.reset_counts()}
            t = entry["tier_b"]
            log(f"epoch {epoch + 1} tier-B negatives: {t['drawn']:,} drawn for {t['molecules']:,} positives ({t['share_of_k']:.3f} of the K), "
                f"{t['windows_without_tier_b']:,} windows without a tier-B row, {t['short']} short, {t['excluded']} excluded; unique per step: "
                f"{t['negatives_tier_b'] / t['curriculum_steps']:.0f} tier B, {t['negatives_tier_a'] / t['curriculum_steps']:.0f} tier A; "
                f"fingerprints {t['fingerprints']['computed']:,} computed, hit rate {t['fingerprints']['hit_rate']:.3f}, {t['fingerprints']['failures']} failures, "
                f"{t['fingerprints']['seconds']:.0f} s; sampling {t['sample_s']:.0f} s; {t['curriculum_step_s']:.3f} s per curriculum step")
            if t["curriculum_step_s"] > TIER_B_STEP_LIMIT_S:
                log(f"WARNING: {t['curriculum_step_s']:.2f} s per curriculum step is above {TIER_B_STEP_LIMIT_S} s: the spec says pre-sample instead")
        if data.exact_sampler is not None and ef["curriculum_steps"]:
            exact_tot = ef["exact_lib"] + ef["exact_ann_nonlib"] + ef["exact_pub"]
            entry["exact_formula"] = {
                **ef,
                "curriculum_s": round(ef["curriculum_s"], 1),
                "sample_s": round(ef["sample_s"], 2),
                "exact_total": exact_tot,
                "exact_hit_share": round(exact_tot / max(ef["asked"], 1), 4),
                "molecules_with_exact_share": round(ef["with_exact"] / max(ef["molecules"], 1), 4),
                "pubchem_share_of_exact": round(ef["exact_pub"] / max(exact_tot, 1), 4),
                "pubchem_share_of_asked": round(ef["exact_pub"] / max(ef["asked"], 1), 4),
                "curriculum_step_s": round(ef["curriculum_s"] / ef["curriculum_steps"], 3),
            }
            e = entry["exact_formula"]
            log(
                f"epoch {epoch + 1} exact-formula negatives: {e['exact_total']:,}/{e['asked']:,} ({e['exact_hit_share']:.1%} exact-formula, "
                f"{e['molecules_with_exact_share']:.1%} pos had >=1 exact; lib={e['exact_lib']:,}, ann-nonlib={e['exact_ann_nonlib']:,}, "
                f"pub={e['exact_pub']:,} [{e['pubchem_share_of_exact']:.1%} of exact / {e['pubchem_share_of_asked']:.1%} of K]); "
                f"unique/step exact={e['unique_exact']/e['curriculum_steps']:.0f}, poolA_fb={e['unique_pool_a']/e['curriculum_steps']:.0f}; "
                f"self_hits={e['self_hits']}, sample={e['sample_s']:.1f}s, {e['curriculum_step_s']:.3f}s/step"
            )
        record["epochs"].append(entry)
        metric, metric_group = selection_metric(val, cfg.selection_source)
        if not selection_open and not curriculum.pending(step):
            selection_open, selected_from = True, epoch + 1
            best_mrr, best_epoch, bad_epochs = -1.0, -1, 0
            best_ema_mrr, best_ema_epoch = -1.0, -1
            log(f"the curriculum has run: best.pt is now chosen among the epochs from {epoch + 1} on")
        groups_str = " ".join(
            f"{g} {v['mrr@25']:.4f} (gob {v.get('gain_over_blind', 0.0):+.4f}, n {v['n']})"
            for g, v in val["groups"].items() if v.get("n")
        )
        ad_val_str = " ".join(
            f"{a}={v['mrr@25']:.4f}(n={v['n']})"
            for a, v in val.get("by_adduct", {}).items() if v.get("n")
        )
        pol_val_str = " ".join(
            f"{p}={v['mrr@25']:.4f}(n={v['n']})"
            for p, v in val.get("by_polarity", {}).items() if v.get("n")
        )
        ef_val_str = ""
        if "exact_formula_panel" in val:
            ep_v = val["exact_formula_panel"]
            ef_val_str = f"; exact-formula val MRR@25 {ep_v['mrr@25']:.4f} (gob {ep_v.get('gain_over_blind', 0.0):+.4f}, n {ep_v['n']})"
        loss_str = "none" if entry["loss"] is None else f"{entry['loss']:.4f}"
        log(f"epoch {epoch + 1}: loss {loss_str}; val MRR@25 {val['mrr@25']:.4f} (blind {val.get('blind_mrr@25', 0.0):.4f}, "
            f"gain_over_blind {val.get('gain_over_blind', 0.0):+.4f}) hit@1 {val['hit@1']:.4f} hit@25 {val['hit@25']:.4f} "
            f"(n {val['n']}, {val.get('answer_absent', 0)} absent, mode {val.get('val_mode', cfg.val_mode)}); "
            f"by group {groups_str}{ef_val_str}; selection on {metric_group}; {train_s:.0f} s train, {val_s:.0f} s val")
        if ad_val_str or pol_val_str:
            log(f"epoch {epoch + 1} val slices: adducts [{ad_val_str}] | polarity [{pol_val_str}]")

        ep_num = epoch + 1
        model.save(ckpt_dir / "last.pt", asdict(cfg), {"epoch": ep_num, "val": val})
        if ema is not None:
            if val_ema is not None:
                ema_metric, ema_metric_group = selection_metric(val_ema, cfg.selection_source)
                ema_ef = ""
                if "exact_formula_panel" in val_ema:
                    ep_e = val_ema["exact_formula_panel"]
                    ema_ef = f"; exact-formula {ep_e['mrr@25']:.4f} (rest {ep_e['groups']['rest']['mrr@25']:.4f})"
                log(f"epoch {ep_num} val_ema: MRR@25 {val_ema['mrr@25']:.4f} (rest {val_ema['groups']['rest']['mrr@25']:.4f}){ema_ef}; "
                    f"selection {ema_metric_group}={ema_metric:.4f}")
                ema.save(ckpt_dir / "ema.pt", model, asdict(cfg), {"epoch": ep_num, "val": val_ema, "val_is_raw_model": False})
                if ema_metric > best_ema_mrr:
                    best_ema_mrr, best_ema_epoch = ema_metric, ep_num
                    ema.save(ckpt_dir / "best_ema.pt", model, asdict(cfg), {"epoch": ep_num, "val": val_ema, "val_is_raw_model": False})
            else:
                ema.save(ckpt_dir / "ema.pt", model, asdict(cfg), {"epoch": ep_num, "val": val, "val_is_raw_model": True})
        epoch_ran_curriculum = tb["curriculum_steps"] > 0
        if (cfg.save_curriculum_epochs and epoch_ran_curriculum) or cfg.keep_last_k > 0:
            ep_ckpt = ckpt_dir / f"epoch_{ep_num:03d}.pt"
            model.save(ep_ckpt, asdict(cfg), {"epoch": ep_num, "val": val, "curriculum_active": epoch_ran_curriculum})
            if cfg.save_curriculum_epochs and epoch_ran_curriculum:
                curriculum_saved_epochs.add(ep_num)
            recent_epoch_ckpts.append((ep_num, ep_ckpt))
            if cfg.keep_last_k > 0:
                keep_recent_nums = {n for n, _ in recent_epoch_ckpts[-cfg.keep_last_k:]}
                survivors: list[tuple[int, Path]] = []
                for n_old, p_old in recent_epoch_ckpts:
                    if n_old in keep_recent_nums or n_old in curriculum_saved_epochs:
                        survivors.append((n_old, p_old))
                    else:
                        p_old.unlink(missing_ok=True)
                recent_epoch_ckpts = survivors
        should_stop = False
        if metric > best_mrr:
            best_mrr, best_epoch, bad_epochs = metric, ep_num, 0
            model.save(ckpt_dir / "best.pt", asdict(cfg), {"epoch": ep_num, "val": val})
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                if curriculum.pending(step):
                    log(f"no improvement for {bad_epochs} epochs; early stop deferred until the curriculum (from step {curriculum.start_step}) has run")
                else:
                    log(f"early stop: no improvement for {cfg.patience} epochs")
                    should_stop = True
        _write_jsonl({"event": "epoch", **entry})
        record["best"] = {"epoch": best_epoch, "mrr@25": best_mrr, "selection": metric_group, "selected_from_epoch": selected_from}
        if ema is not None and cfg.validate_ema:
            record["best_ema"] = {"epoch": best_ema_epoch, "mrr@25": best_ema_mrr, "selection": metric_group, "selected_from_epoch": selected_from}
        record["checkpoints"] = {
            "best": str(ckpt_dir / "best.pt"),
            "last": str(ckpt_dir / "last.pt"),
            "ema": str(ckpt_dir / "ema.pt") if ema is not None else None,
            **({"best_ema": str(ckpt_dir / "best_ema.pt")} if (ema is not None and cfg.validate_ema) else {}),
            "epochs": [str(p) for _, p in recent_epoch_ckpts if p.exists()],
        }
        record["elapsed_s"] = timer.elapsed()
        if tier_b_fps is not None:
            record["negatives"].update(tier_b_totals(record["epochs"]))
        (Path(cfg.results_dir) / f"{run}.json").write_text(json.dumps(_json_safe(record), indent=1, allow_nan=False, default=str) + "\n")
        if on_epoch is not None:
            on_epoch()
        if should_stop:
            break
    if tier_b_fps is not None:
        tier_b_fps.close()
        record["negatives"].update(tier_b_totals(record["epochs"]))
    record["best"] = {"epoch": best_epoch, "mrr@25": best_mrr, "selection": metric_group, "selected_from_epoch": selected_from, "checkpoint": str(ckpt_dir / "best.pt")}
    if ema is not None and cfg.validate_ema:
        record["best_ema"] = {"epoch": best_ema_epoch, "mrr@25": best_ema_mrr, "selection": metric_group, "selected_from_epoch": selected_from, "checkpoint": str(ckpt_dir / "best_ema.pt")}
    record["checkpoints"] = {
        "best": str(ckpt_dir / "best.pt"),
        "last": str(ckpt_dir / "last.pt"),
        "ema": str(ckpt_dir / "ema.pt") if ema is not None else None,
        **({"best_ema": str(ckpt_dir / "best_ema.pt")} if (ema is not None and cfg.validate_ema) else {}),
        "epochs": [str(p) for _, p in recent_epoch_ckpts if p.exists()],
    }
    record["elapsed_s"] = timer.elapsed()
    (Path(cfg.results_dir) / f"{run}.json").write_text(json.dumps(_json_safe(record), indent=1, allow_nan=False, default=str) + "\n")
    log(f"done: best epoch {best_epoch} MRR@25 {best_mrr:.4f}; {record['elapsed_s']} s; record {Path(cfg.results_dir) / f'{run}.json'}")
    return record


TIER_B_STEP_LIMIT_S = 1.5  # docs/rankers/ranker_tierb_negatives.md: above this mean per curriculum step, pre-sample instead


def tier_b_totals(epochs: list[dict]) -> dict:
    """The tier-B counts of a run summed over its epochs (those with a `tier_b` entry): the draws, the share of the
    K, the windows without a tier-B row, the unique negatives of each tier, the fingerprints (rows, cache hits and
    hit rate, computed, failures, seconds), the sampling seconds and the mean seconds per curriculum step."""
    entries = [e["tier_b"] for e in epochs if e.get("tier_b")]
    if not entries:
        return {}
    out = {k: sum(e[k] for e in entries) for k in ("molecules", "drawn", "windows_without_tier_b", "short", "excluded", "negatives_tier_a", "negatives_tier_b",
                                                   "curriculum_steps", "curriculum_s", "sample_s")}
    fps = {k: sum(e["fingerprints"][k] for e in entries) for k in ("rows", "hits", "computed", "failures", "seconds")}
    fps.update({"hit_rate": fps["hits"] / fps["rows"] if fps["rows"] else 0.0, "seconds": round(fps["seconds"], 1)})
    asked = sum(e["k"] * e["molecules"] for e in entries)
    out.update({"curriculum_s": round(out["curriculum_s"], 1), "sample_s": round(out["sample_s"], 2), "fingerprints": fps,
                "share_of_k": out["drawn"] / asked if asked else 0.0, "curriculum_step_s": out["curriculum_s"] / out["curriculum_steps"] if out["curriculum_steps"] else 0.0})
    return out


def parse_overrides(items: list[str]) -> dict:
    """key=value pairs typed as the dataclass field's type (json for lists and dicts)."""
    fields = {f.name: f for f in dataclasses.fields(Config)}
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        if key not in fields:
            raise ValueError(f"unknown config field {key!r}")
        kind = fields[key].type
        if kind in ("bool",):
            out[key] = value.lower() in ("1", "true", "yes")
        elif kind in ("bool | None",):
            out[key] = None if value.lower() == "none" else (value.lower() in ("1", "true", "yes"))
        elif kind in ("int", "int | None"):
            out[key] = None if value.lower() == "none" else int(value)
        elif kind in ("float", "float | None"):
            out[key] = None if value.lower() == "none" else float(value)
        elif kind in ("list", "dict | None"):
            out[key] = json.loads(value)
        else:
            out[key] = value
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default="E0", choices=list(PRESETS))
    ap.add_argument("--smoke", action="store_true", help="2,000 training molecules, 200 validation, 2 epochs, batch 32, CPU")
    ap.add_argument("--device", default=None, help="auto (default: cuda when available, else cpu), cpu, cuda, mps")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr-pretrained", type=float, default=None)
    ap.add_argument("--lr-new", type=float, default=None)
    ap.add_argument("--lr-fourier-ext", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--learn-temperature", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--condition-dropout", type=float, default=None)
    ap.add_argument("--warmup-steps", "--lr-warmup-steps", dest="warmup_steps", type=int, default=None, help="explicit linear LR warmup steps at step 0")
    ap.add_argument("--lr-warmup-epochs", type=float, default=None, help="linear LR warmup at step 0 in epochs (default 0.5)")
    ap.add_argument("--unfreeze-warmup-steps", type=int, default=None, help="explicit linear LR warmup steps for pretrained_* upon unfreeze")
    ap.add_argument("--unfreeze-warmup-epochs", type=float, default=None, help="linear LR warmup for pretrained_* upon unfreeze in epochs (default 1.0)")
    ap.add_argument("--val-mode", default=None, choices=list(VAL_MODES), help="validation pooling mode (default deterministic_pooled)")
    ap.add_argument("--val-exact-formula-panel", default=None, help="optional exact-formula validation candidate panel parquet")
    ap.add_argument("--selection-source", default=None, choices=list(SELECTION_SOURCES), help="metric source for best checkpoint selection")
    ap.add_argument("--ema-decay", type=float, default=None, help="optional EMA decay (e.g. 0.999; 0.0 = off)")
    ap.add_argument("--validate-ema", action=argparse.BooleanOptionalAction, default=None, help="validate EMA weights per epoch and save best_ema.pt")
    ap.add_argument("--strict-exclude-14", action=argparse.BooleanOptionalAction, default=None, help="enforce full-key + 14-char prefix zero-leakage exclusion")
    ap.add_argument("--library-adduct-weights", default=None, help="within-molecule real-library adduct weighting preset or spec")
    ap.add_argument("--track-extended-adducts", action=argparse.BooleanOptionalAction, default=None, help="track all 10 target adducts in obs and val")
    ap.add_argument("--save-curriculum-epochs", action=argparse.BooleanOptionalAction, default=None, help="save epoch_NNN.pt for every curriculum epoch")
    ap.add_argument("--keep-last-k", type=int, default=None, help="keep the last K epoch_NNN.pt checkpoints")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides as key=value")
    args = ap.parse_args()
    overrides = parse_overrides(args.set)
    for key, value in (
        ("device", args.device),
        ("run_name", args.run_name),
        ("epochs", args.epochs),
        ("batch_size", args.batch_size),
        ("lr_pretrained", args.lr_pretrained),
        ("lr_new", args.lr_new),
        ("lr_fourier_ext", args.lr_fourier_ext),
        ("weight_decay", args.weight_decay),
        ("temperature", args.temperature),
        ("learn_temperature", args.learn_temperature),
        ("condition_dropout", args.condition_dropout),
        ("lr_warmup_steps", args.warmup_steps),
        ("lr_warmup_epochs", args.lr_warmup_epochs),
        ("unfreeze_warmup_steps", args.unfreeze_warmup_steps),
        ("unfreeze_warmup_epochs", args.unfreeze_warmup_epochs),
        ("val_mode", args.val_mode),
        ("val_exact_formula_panel", args.val_exact_formula_panel),
        ("selection_source", args.selection_source),
        ("ema_decay", args.ema_decay),
        ("validate_ema", args.validate_ema),
        ("strict_exclude_14", args.strict_exclude_14),
        ("library_adduct_weights", args.library_adduct_weights),
        ("track_extended_adducts", args.track_extended_adducts),
        ("save_curriculum_epochs", args.save_curriculum_epochs),
        ("keep_last_k", args.keep_last_k),
    ):
        if value is not None:
            overrides[key] = value
    cfg = make_config(args.preset, args.smoke, **overrides)
    train(cfg)


if __name__ == "__main__":
    main()
