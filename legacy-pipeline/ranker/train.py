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
import dataclasses
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import torch  # noqa: E402

from ranker import CHECKPOINTS, DREAMS_CHECKPOINT, EXCLUDE_KEYS, FINGERPRINTS, LIBRARY, POOL, RESULTS  # noqa: E402
from ranker.data import MoleculeSampler, SpectrumStore, exclude_keys, library_key_sets, load_spectra, molecule_polarities, molecule_split, read_molecule_table  # noqa: E402
from ranker.loss import info_nce  # noqa: E402
from ranker.model import PairModel, amp_enabled, apply_regime, build_model, cosine_decay, curriculum_restart, linear_warmup  # noqa: E402
from ranker.negatives import Curriculum, PoolArrays, TierBFingerprints, TierBSampler, Windows, draw_negatives, load_pool, negative_exclusions  # noqa: E402
from ranker.structures import FingerprintSet, ensure_fingerprints  # noqa: E402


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
    lr_scratch: float = 1e-4  # a backbone trained from scratch (E4): DreaMS's own pretraining rate, in its own group under a linear warm-up
    scratch_warmup_steps: int = 5000  # DreaMS pretrained with 5,000 linear warm-up steps at batch 256; clamped to SCRATCH_WARMUP_MAX_SHARE of the run
    weight_decay: float = 0.01
    warmup_epochs: int = 1  # frozen warm-up before the regime applies (none when the regime is frozen)
    epochs: int = 20
    patience: int = 3
    temperature: float = 0.05
    learn_temperature: bool = False
    condition_dropout: float = 0.1  # adduct (and instrument) tokens replaced by unknown with this probability
    energy_dropout: float = 0.5  # the energy token: a known energy list on a timsTOF spectrum means enveda-180, so it is hidden half the time
    grad_clip: float = 1.0
    mixed_precision: bool = True  # bfloat16 autocast on CUDA for the transformer and the structure encoder, never the m/z front end
    n_val_molecules: int = 3000
    n_train_molecules: int | None = None  # all when None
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
    split_manifest: str = ""  # opt-in frozen source/family membership; unknown identities fail closed
    fingerprints_dir: str = str(FINGERPRINTS)
    checkpoints_dir: str = str(CHECKPOINTS)
    results_dir: str = str(RESULTS)
    pool_cache_dir: str = ""  # default: the fingerprints' parent (build/ranker)
    backbone_args_override: dict | None = None  # the from-scratch backbone's architecture (tests use a tiny one)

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


class Data:
    """Everything the loop reads: spectra, molecules, fingerprints, pool windows."""

    def __init__(self, cfg: Config, log):
        timer = time.time()
        ex = exclude_keys(cfg.exclude_keys)
        row_keys, row_smiles = read_molecule_table(cfg.library, log)
        smiles_of = {}
        for k, s in zip(row_keys, row_smiles):
            smiles_of.setdefault(k, s)
        from ranker.provenance import clean_membership, clean_negative_exclusions
        self.split_guard, train_keys, val_keys = clean_membership(cfg, row_keys, smiles_of, ex)
        if self.split_guard is None:
            train_keys, val_keys = molecule_split(row_keys, ex, cfg.n_val_molecules, cfg.n_train_molecules)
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
        self.molecules = train_keys + val_keys
        self.n_train, self.n_val = len(train_keys), len(val_keys)
        self.index = {k: i for i, k in enumerate(self.molecules)}
        self.library_fps = fps
        self.masses = fps.mass[[fps.index[k] for k in self.molecules]]
        self.synthetic = np.fromiter((k in e180 for k in self.molecules), bool, len(self.molecules))  # enveda-180 only
        log(f"molecules: {self.n_train:,} training, {self.n_val:,} validation, {len(ex):,} benchmark keys excluded, {len(dropped)} dropped (no fingerprint)")
        self.store = load_spectra(cfg.library, set(self.molecules), self.index, row_keys, log=log)
        self.rows = self.store.rows_by_molecule(len(self.molecules))
        empty = [i for i, r in enumerate(self.rows) if len(r) == 0]
        if empty:
            raise RuntimeError(f"{len(empty)} molecules have no spectra after loading")
        syn_train, syn_val = int(self.synthetic[:self.n_train].sum()), int(self.synthetic[self.n_train:].sum())
        syn_spectra = int(self.synthetic[self.store.molecule[self.store.molecule < self.n_train]].sum())
        n_train_spectra = int((self.store.molecule < self.n_train).sum())
        self.source_counts = {"enveda180_train_molecules": syn_train, "enveda180_train_spectra": syn_spectra, "train_spectra": n_train_spectra,
                              "enveda180_val_molecules": syn_val}
        if polarity_counts is not None:  # only when the flag is on, so the default path's record is unchanged
            self.source_counts["polarity_match"] = polarity_counts
        log(f"enveda-180 only: {syn_train:,} of {self.n_train:,} training molecules ({syn_train / max(self.n_train, 1):.1%}), "
            f"{syn_spectra:,} of {n_train_spectra:,} training spectra ({syn_spectra / max(n_train_spectra, 1):.1%}); {syn_val:,} of {self.n_val:,} validation molecules")
        # the pool and the windows (negatives for training molecules, candidates for validation molecules)
        pool_table = load_pool(cfg.pool, cfg.pool_tiers, cfg.pool_cache_dir or Path(cfg.fingerprints_dir).parent, log)
        self.pool = PoolArrays(pool_table)
        # negatives never include a benchmark key or one of its pool aliases (ranker.negatives.negative_exclusions)
        self.negative_excluded = negative_exclusions(cfg.exclude_keys) | clean_negative_exclusions(self.split_guard, self.pool.keys, self.pool.smiles)
        self.windows = Windows.build(self.pool, self.masses, self.molecules, self.negative_excluded, cfg.ppm, set(row_keys))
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
        valid = np.fromiter((k in self.pool_fps for k in self.pool.keys), bool, self.pool.n) if len(needed) else np.zeros(self.pool.n, bool)
        raw_sizes = self.windows.sizes()
        # rows without a fingerprint leave the windows: parse failures, and every training-window row when there are
        # no hard negatives (those windows are then unused)
        self.windows = self.windows.subset(valid[self.windows.rows])
        if self.split_guard:
            # Confirmation and unregistered structures cannot enter model-selection
            # candidate windows, even when they are never sampled as negatives.
            admitted = np.array([k in self.split_guard.lookup and self.split_guard.partition(k) in ('train', 'development')
                                 for k in self.pool.keys], dtype=bool)
            self.windows = self.windows.subset(admitted[self.windows.rows])
            self.split_guard.require(self.pool.keys[self.windows.rows[self.windows.offsets[self.n_train]:]], ('train', 'development'))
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
            self.tier_b = TierBSampler.load(cfg.pool, self.negative_excluded, log)
            if self.split_guard:
                # B keys absent from the frozen train registry are excluded without trusting arbitrary pool keys.
                allowed = {k for r in self.split_guard.rows if r["partition"] == "train" for k in [r["molecule_id"], *r["aliases"], *r["metric_keys"]]}
                self.tier_b.is_benchmark |= ~pc.is_in(self.tier_b.keys, value_set=pa.array(sorted(allowed), self.tier_b.keys.type)).to_numpy(zero_copy_only=False)
            lo, hi = self.tier_b.window_bounds(self.masses[:self.n_train], cfg.ppm)
            sizes_b = hi - lo
            library_rows = int(pc.is_in(self.tier_b.keys, value_set=pa.array(sorted(set(row_keys)), self.tier_b.keys.type)).to_numpy(zero_copy_only=False).sum())
            self.source_counts["tier_b"] = {"rows": self.tier_b.n, "benchmark_rows": int(self.tier_b.is_benchmark.sum()), "library_rows": library_rows,
                                            "train_windows_without_tier_b": int((sizes_b == 0).sum()), "train_window_median": float(np.median(sizes_b)) if len(sizes_b) else 0.0,
                                            "train_window_p90": float(np.percentile(sizes_b, 90)) if len(sizes_b) else 0.0}
            c = self.source_counts["tier_b"]
            log(f"tier-B negatives: {c['rows']:,} tier-B rows ({c['benchmark_rows']} benchmark keys, {c['library_rows']} library keys); training windows at "
                f"{cfg.ppm} ppm: median {c['train_window_median']:.0f}, p90 {c['train_window_p90']:.0f} tier-B rows, {c['train_windows_without_tier_b']:,} without one")

    def structure_features(self, molecule_indices) -> torch.Tensor:
        return self.library_fps.tensor([self.molecules[i] for i in molecule_indices])

    def pool_features(self, pool_rows) -> torch.Tensor:
        return self.pool_fps.tensor([self.pool.keys[i] for i in pool_rows])


def retrieval_summary(rr: np.ndarray, hit1: np.ndarray, hit25: np.ndarray) -> dict:
    n = len(rr)
    return {"n": int(n), "mrr@25": float(rr.mean()) if n else 0.0, "hit@1": float(hit1.mean()) if n else 0.0, "hit@25": float(hit25.mean()) if n else 0.0}


def selection_metric(val: dict) -> tuple[float, str]:
    """(the value early stopping and best.pt follow, its name): the `rest` group's MRR@25 when that group has molecules,
    else the overall MRR@25 (a validation set with no non-enveda-180 molecule)."""
    rest = val.get("groups", {}).get("rest", {})
    return (rest["mrr@25"], "rest") if rest.get("n") else (val["mrr@25"], "overall")


def validate(model: PairModel, data: Data, rng: np.random.Generator, device: torch.device, batch_size: int = 256) -> dict:
    """MRR@25, hit@1 and hit@25 of ranking each validation molecule's window by cosine over one sampled spectrum, on
    the run's precision path (model.autocast); overall and per source group (`enveda180`, `rest`)."""
    model.eval()
    mols = np.arange(data.n_train, data.n_train + data.n_val)
    if len(mols) == 0:
        return {"n": 0, "mrr@25": 0.0, "hit@1": 0.0, "hit@25": 0.0, "groups": {"rest": {"n": 0}, "enveda180": {"n": 0}}}
    rows = np.array([data.rows[m][rng.integers(len(data.rows[m]))] for m in mols])
    with torch.no_grad(), model.autocast(device):
        spec = torch.cat([model.encode_spectra(data.store.batch(rows[i:i + batch_size]).to(device)).cpu() for i in range(0, len(rows), batch_size)])
        cand_rows = np.unique(data.windows.rows[data.windows.offsets[data.n_train]:])
        if getattr(data, "exposure", None):
            data.exposure.validate(mols, rows, cand_rows)
        cand = {}
        for i in range(0, len(cand_rows), 4096):
            e = model.encode_structures(data.pool_features(cand_rows[i:i + 4096]).to(device)).cpu()
            for r, v in zip(cand_rows[i:i + 4096], e):
                cand[int(r)] = v
    rr, ranks, sizes, absent = [], [], [], 0
    for j, m in enumerate(mols):
        w = data.windows.rows_of(int(m))
        is_self, _ = data.windows.flags_of(int(m))
        sizes.append(len(w))
        if len(w) == 0 or not is_self.any():
            absent += 1
            rr.append(0.0)
            ranks.append(0)
            continue
        scores = torch.stack([cand[int(r)] for r in w]) @ spec[j]
        order = torch.argsort(scores, descending=True, stable=True).numpy()
        rank = int(np.flatnonzero(is_self[order])[0]) + 1
        rr.append(1.0 / rank if rank <= 25 else 0.0)
        ranks.append(rank)
    rr, ranks = np.array(rr), np.array(ranks)
    hit1, hit25 = ranks == 1, (ranks >= 1) & (ranks <= 25)
    syn = data.synthetic[mols]
    out = retrieval_summary(rr, hit1, hit25)
    out.update({"answer_absent": absent, "window_median": float(np.median(sizes)),
                "groups": {"rest": retrieval_summary(rr[~syn], hit1[~syn], hit25[~syn]), "enveda180": retrieval_summary(rr[syn], hit1[syn], hit25[syn])}})
    return out


def parameter_groups(model: PairModel, cfg: Config) -> list[dict]:
    """The optimiser's learning-rate groups: the DreaMS weights at lr_pretrained (`pretrained`), everything new at
    lr_new (`new`). A backbone built from scratch (E4) has no pretrained weight and is not a small addition either: it
    gets its own group at lr_scratch (`scratch`, DreaMS's pretraining rate), which train() warms up linearly. At
    lr_pretrained it would barely move and the initialisation ablation would compare DreaMS against an untrained
    encoder; at lr_new with no warm-up a 95 M-parameter transformer trains from random weights at ten times the rate
    DreaMS itself was pretrained with."""
    backbone = model.spectrum_encoder.pretrained_parameters()
    new = model.spectrum_encoder.new_parameters() + list(model.structure_encoder.parameters()) + [p for p in model.temperature.parameters() if p.requires_grad]
    if cfg.backbone_init != "dreams":
        return [{"params": backbone, "lr": cfg.lr_scratch, "name": "scratch"}, {"params": new, "lr": cfg.lr_new, "name": "new"}]
    return [{"params": backbone, "lr": cfg.lr_pretrained, "name": "pretrained"}, {"params": new, "lr": cfg.lr_new, "name": "new"}]


def scratch_warmup_steps(cfg: Config, total_steps: int) -> int:
    """The from-scratch warm-up of the run: cfg.scratch_warmup_steps clamped to SCRATCH_WARMUP_MAX_SHARE of the steps
    (at least one), so a smoke-sized run still warms up; 0 for a DreaMS-initialised backbone."""
    if cfg.backbone_init == "dreams":
        return 0
    return max(1, min(cfg.scratch_warmup_steps, int(total_steps * SCRATCH_WARMUP_MAX_SHARE)))


def group_learning_rates(cfg: Config, step: int, lr_mult: float, scratch_warmup: int = 0) -> dict[str, float]:
    """The rate of every group at `step`: its base rate times the run's multiplier (the cosine decay, or the curriculum
    restart); the `scratch` group also times its linear warm-up, so after the warm-up it follows the same schedule as
    the others."""
    return {"pretrained": cfg.lr_pretrained * lr_mult, "new": cfg.lr_new * lr_mult, "scratch": cfg.lr_scratch * lr_mult * linear_warmup(step, scratch_warmup)}


def set_train_mode(model: PairModel, regime: str) -> None:
    """Train mode with DreaMS's dropouts, except that a frozen backbone runs in eval mode (deterministic features)."""
    model.train()
    if regime == "frozen":
        model.spectrum_encoder.backbone.eval()


def train(cfg: Config, log=None) -> dict:
    run = cfg.name()
    n_tier_b = cfg.tier_b_negatives()  # validates the tier-B fields before anything is loaded
    ckpt_dir = Path(cfg.checkpoints_dir) / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    log = log or make_log(ckpt_dir / "train.log")
    timer = Timer()
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    log(f"run {run}: preset {cfg.preset}, regime {cfg.regime}, structure encoder {cfg.structure_encoder}, backbone {cfg.backbone_init}, "
        f"hard negatives {cfg.hard_negatives}" + (f" ({n_tier_b} of {cfg.k_negatives} from tier B)" if n_tier_b else "")
        + f", condition dropout {cfg.condition_dropout} (energy {cfg.energy_dropout}), instrument token {cfg.use_instrument_token}, device {device}")

    t0 = time.time()
    data = Data(cfg, log)
    timer.stage("data", t0)
    from ranker.provenance import Exposure
    data.exposure = Exposure(cfg, data)

    t0 = time.time()
    model = build_model(cfg.dreams_checkpoint, cfg.structure_encoder, cfg.backbone_init, tuple(cfg.fourier_periods), cfg.condition_mode,
                        cfg.temperature, cfg.learn_temperature, cfg.backbone_args_override, log, cfg.mixed_precision, cfg.use_instrument_token).to(device)
    warmup_epochs = cfg.warmup_epochs if cfg.regime != "frozen" and cfg.backbone_init == "dreams" else 0
    regime_now = "frozen" if warmup_epochs else cfg.regime
    counts = apply_regime(model.spectrum_encoder, regime_now)
    log(f"regime {regime_now} ({'warm-up' if warmup_epochs else 'from the start'}): {counts}")
    groups = parameter_groups(model, cfg)
    log("learning-rate groups: " + ", ".join(f"{g['name']} {g['lr']:g} ({sum(p.numel() for p in g['params']):,} parameters)" for g in groups))
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    sampler = MoleculeSampler(data.rows[:data.n_train], cfg.batch_size, rng, data.masses[:data.n_train], data.synthetic[:data.n_train], cfg.synthetic_cap, cfg.batch_mode)
    log(f"epoch: {sampler.n_epoch:,} molecules of {data.n_train:,} ({sampler.n_synthetic_kept:,} enveda-180 of {int(data.synthetic[:data.n_train].sum()):,}, "
        f"cap {cfg.synthetic_cap:.0%}); batches {cfg.batch_mode}")
    steps_per_epoch = min(sampler.batches_per_epoch(), cfg.max_steps_per_epoch or 10**9)
    total_steps = steps_per_epoch * cfg.epochs
    curriculum = Curriculum(cfg.k_negatives if cfg.hard_negatives else 0, cfg.curriculum_final_share, total_steps, cfg.negative_library_share)
    use_amp = amp_enabled(cfg.mixed_precision, device)
    curriculum_warmup = min(cfg.curriculum_warmup_steps, max(1, (total_steps - curriculum.start_step) // 2)) if cfg.hard_negatives else 0
    scratch_warmup = scratch_warmup_steps(cfg, total_steps)
    timer.stage("model", t0)
    log(f"{steps_per_epoch} steps per epoch, {total_steps} in all; curriculum from step {curriculum.start_step if cfg.hard_negatives else 'never'}"
        + (f" with the learning rate restarted at {cfg.curriculum_lr_restart:g} of peak after a {curriculum_warmup}-step warm-up" if cfg.hard_negatives else "")
        + (f"; the from-scratch backbone warms up linearly over {scratch_warmup} steps" if scratch_warmup else "")
        + f"; bf16 autocast {use_amp}; {timer.elapsed()} s so far")
    schedule = {"steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "curriculum_start_step": curriculum.start_step if cfg.hard_negatives else None,
                "curriculum_warmup_steps": curriculum_warmup, "scratch_warmup_steps": scratch_warmup, "lr": {g["name"]: g["lr"] for g in groups}}

    record = {"run": run, "config": asdict(cfg), "hardware": hardware(device), "backbone": {k: model.backbone_args.get(k) for k in ("d_model", "n_layers", "n_heads", "d_fourier", "d_peak")},
              "data": {"train_molecules": data.n_train, "val_molecules": data.n_val, "spectra": data.store.n, "pool_rows": data.pool.n, **data.source_counts,
                       "epoch_molecules": sampler.n_epoch, "epoch_enveda180_molecules": sampler.n_synthetic_kept},
              "regime_counts": counts, "schedule": schedule, "epochs": [], "best": None, "stages_s": timer.stages}
    best_mrr, best_epoch, bad_epochs, step = -1.0, -1, 0, 0
    # with the curriculum, best.pt is chosen among the epochs after it has started: until then the best epoch so far is
    # kept as an interim best.pt and the selection restarts (best, patience) at the first epoch that ran a hard negative
    selection_open, selected_from = not cfg.hard_negatives, 1
    lr_mult = 1.0
    tier_b_fps = TierBFingerprints(data.tier_b, cfg.negative_tier_b_processes) if data.tier_b is not None else None
    if tier_b_fps is not None:
        record["negatives"] = {"path": "on_the_fly", "tier_b_per_positive": n_tier_b, "tier_a_per_positive": cfg.k_negatives - n_tier_b,
                               "processes": cfg.negative_tier_b_processes}
    for epoch in range(cfg.epochs):
        if warmup_epochs and epoch == warmup_epochs:
            counts = apply_regime(model.spectrum_encoder, cfg.regime)
            log(f"warm-up over: regime {cfg.regime}: {counts}")
            record["regime_counts_after_warmup"] = counts
        set_train_mode(model, "frozen" if (warmup_epochs and epoch < warmup_epochs) else cfg.regime)
        t_epoch, losses, n_neg = time.time(), [], 0
        tb = {"molecules": 0, "drawn": 0, "windows_without_tier_b": 0, "short": 0, "excluded": 0, "negatives_tier_a": 0, "negatives_tier_b": 0,
              "curriculum_steps": 0, "curriculum_s": 0.0, "sample_s": 0.0}
        for b, (mols, rows) in enumerate(sampler.epoch()):
            if b >= steps_per_epoch:
                break
            t_step = time.time()
            lr_mult = curriculum_restart(step, total_steps, curriculum.start_step, cfg.curriculum_lr_restart, curriculum_warmup) if cfg.hard_negatives else cosine_decay(step, total_steps)
            rates = group_learning_rates(cfg, step, lr_mult, scratch_warmup)
            for g in opt.param_groups:
                g["lr"] = rates[g["name"]]
            batch = data.store.batch(rows, cfg.condition_dropout, rng, cfg.energy_dropout).to(device)
            feats = data.structure_features(mols).to(device)
            negatives = None
            consumed_negatives = []
            active = curriculum.active(step)
            if active:
                t_draw = time.time()
                neg_rows, b_rows, c = draw_negatives(curriculum, data.windows, mols, rng, data.pool.keys, {data.molecules[m] for m in mols},
                                                     data.tier_b, data.masses[mols], n_tier_b, cfg.ppm)
                t_draw = time.time() - t_draw  # both tiers' draws
                parts = [data.pool_features(neg_rows)] if len(neg_rows) else []
                consumed_negatives.extend(data.pool.keys[neg_rows].tolist())
                if c is not None:  # tier-B negatives: their fingerprints on the fly, appended after the tier-A ones
                    for key in ("molecules", "drawn", "windows_without_tier_b", "short", "excluded"):
                        tb[key] += c[key]
                    tb["sample_s"] += t_draw
                    tb["negatives_tier_a"] += len(neg_rows)
                    if len(b_rows):
                        parts.append(tier_b_fps.features(b_rows))
                        consumed_negatives.extend(k for k in data.tier_b.keys_at(b_rows) if tier_b_fps.cache[k] is not None)
                        tb["negatives_tier_b"] += len(parts[-1])
                if parts:
                    negatives = (parts[0] if len(parts) == 1 else torch.cat(parts)).to(device)
                    n_neg += len(negatives)
            data.exposure.consume(mols, rows, consumed_negatives)
            with model.autocast(device):  # the m/z front end stays float32 inside (SpectrumEncoder.front_end)
                spec = model.encode_spectra(batch)
                struct = model.encode_structures(feats)
                neg = model.encode_structures(negatives) if negatives is not None else None
            # the logits outside autocast: the encoders return float32 unit vectors, and a bf16 matmul would quantise
            # cosines near 0.9 by about 0.002 (0.05 in logits at T = 0.05), the size of the gaps between isomers
            loss = info_nce(spec, struct, model.temperature(), neg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], cfg.grad_clip)
            opt.step()
            losses.append(loss.item())
            step += 1
            if active:
                tb["curriculum_steps"] += 1
                tb["curriculum_s"] += time.time() - t_step
            if cfg.log_every and (b + 1) % cfg.log_every == 0:
                log(f"epoch {epoch + 1} step {b + 1}/{steps_per_epoch} loss {np.mean(losses[-cfg.log_every:]):.4f} lr x{lr_mult:.3f} "
                    f"({(time.time() - t_epoch) / (b + 1):.2f} s/step)")
        train_s = timer.stage("train", t_epoch)
        t_val = time.time()
        val = validate(model, data, np.random.default_rng(cfg.seed + 1000 + epoch), device)
        val_s = timer.stage("validate", t_val)
        entry = {"epoch": epoch + 1, "steps": step, "loss": float(np.mean(losses)) if losses else None, "val": val, "negatives_used": n_neg,
                 "temperature": model.temperature.value, "lr_mult": lr_mult, "lr": {g["name"]: g["lr"] for g in opt.param_groups},  # the rates at the epoch's last step
                 "train_s": round(train_s, 1), "val_s": round(val_s, 1)}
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
        record["epochs"].append(entry)
        metric, metric_group = selection_metric(val)
        if not selection_open and not curriculum.pending(step):
            selection_open, selected_from = True, epoch + 1
            best_mrr, best_epoch, bad_epochs = -1.0, -1, 0
            log(f"the curriculum has run: best.pt is now chosen among the epochs from {epoch + 1} on")
        groups = " ".join(f"{g} {v['mrr@25']:.4f} (n {v['n']})" for g, v in val["groups"].items() if v.get("n"))
        log(f"epoch {epoch + 1}: loss {entry['loss']:.4f}; val MRR@25 {val['mrr@25']:.4f} hit@1 {val['hit@1']:.4f} hit@25 {val['hit@25']:.4f} "
            f"(n {val['n']}, {val.get('answer_absent', 0)} absent); by group {groups}; selection on {metric_group}; {train_s:.0f} s train, {val_s:.0f} s val")
        model.save(ckpt_dir / "last.pt", asdict(cfg), {"epoch": epoch + 1, "val": val})
        data.exposure.save(ckpt_dir / "last.pt", epoch + 1)
        if metric > best_mrr:
            best_mrr, best_epoch, bad_epochs = metric, epoch + 1, 0
            model.save(ckpt_dir / "best.pt", asdict(cfg), {"epoch": epoch + 1, "val": val})
            data.exposure.save(ckpt_dir / "best.pt", epoch + 1)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                if curriculum.pending(step):
                    log(f"no improvement for {bad_epochs} epochs; early stop deferred until the curriculum (from step {curriculum.start_step}) has run")
                else:
                    log(f"early stop: no improvement for {cfg.patience} epochs")
                    break
        record["best"] = {"epoch": best_epoch, "mrr@25": best_mrr, "selection": metric_group, "selected_from_epoch": selected_from}
        record["elapsed_s"] = timer.elapsed()
        if tier_b_fps is not None:
            record["negatives"].update(tier_b_totals(record["epochs"]))
        (Path(cfg.results_dir) / f"{run}.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    if tier_b_fps is not None:
        tier_b_fps.close()
        record["negatives"].update(tier_b_totals(record["epochs"]))
    record["best"] = {"epoch": best_epoch, "mrr@25": best_mrr, "selection": metric_group, "selected_from_epoch": selected_from, "checkpoint": str(ckpt_dir / "best.pt")}
    from benchmark.competition.lineage import load_receipt, population
    data.exposure.finalize_selection(ckpt_dir / "best.pt", epoch + 1)
    record["training_receipts"] = {name: load_receipt(str(ckpt_dir / name) + ".training.json", ckpt_dir / name)["identity"] for name in ("best.pt", "last.pt")}
    record["final_selection_exposure"] = {"through_epoch": epoch + 1, "validation": population(data.exposure.selection),
                                           "reason": "best checkpoint selected among all observed validation epochs; gradients retain per-checkpoint cutoff"}
    record["elapsed_s"] = timer.elapsed()
    (Path(cfg.results_dir) / f"{run}.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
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
        elif kind in ("int", "int | None"):
            out[key] = None if value.lower() == "none" else int(value)
        elif kind in ("float",):
            out[key] = float(value)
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
    ap.add_argument("--set", nargs="*", default=[], help="config overrides as key=value")
    args = ap.parse_args()
    overrides = parse_overrides(args.set)
    for key, value in (("device", args.device), ("run_name", args.run_name), ("epochs", args.epochs), ("batch_size", args.batch_size)):
        if value is not None:
            overrides[key] = value
    cfg = make_config(args.preset, args.smoke, **overrides)
    train(cfg)


if __name__ == "__main__":
    main()
