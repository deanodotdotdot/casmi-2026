"""The ranker's cosine, the spectral term (pipeline/docs/isomer-reranking.md, "The recommendation"; pipeline/isomer_rank/README.md): the
archived contrastive ranker `final30` (model.py, featurise.py, fingerprint.py) scores every candidate against the
molecule's query spectra, and the candidate's cosine is the adduct-weighted mean over the molecule's spectra.

  .venv/bin/python -I pipeline/isomer_rank/contrastive.py install    # copy the checkpoint to build/isomer_rank/ranker/
  .venv/bin/python -I pipeline/isomer_rank/contrastive.py install --source CKPT --name sim50.pt   # another checkpoint beside it

The stage runs the checkpoint the shipped `ranker` set was fitted with (its ranker_file; final30.pt when it names none),
and refuses any other with the shipped sets.

Per molecule, as the archive's run-time path computed it (legacy-pipeline/predict/merge.py, molecule_query and combine;
predict/ranker.py, RankerScorer):
  - each query spectrum with a known adduct is embedded (featurise.query_batch: the cleaned peaks as read, the
    precursor, the adduct, the instrument string and the collision energies of the spectra file), batches of 128, float32;
  - the spectra used are those with peaks (all of them when none has a peak), among those whose embedding is finite: a
    spectrum whose embedding is not (which the archive would have let turn its molecule's every cosine into NaN) is
    left out and counted, and a run in which no spectrum's embedding is finite raises (a broken checkpoint or broken
    inputs). A spectrum without a usable precursor never gets here: the ranker's reader (stage.read_spectra with the
    ranker's columns) leaves it out, as the formula stage does;
  - each candidate's Morgan count fingerprint (fingerprint.py) is embedded by the structure encoder, batches of 4,096,
    float32, and rounded through float16 as the archive's precomputed embeddings were;
  - cosine(spectrum, candidate) is the product of the two unit vectors (float32), and the candidate's cosine is
    sum(w * cosines) / sum(w) in float32 (`weighted_mean`: the spectra added in order; the archive's BLAS product
    `w @ cosines` agrees within one float32 step), then float64, w the spectra's adduct weights: ADDUCT_WEIGHTS, the archive's
    table (legacy-pipeline/predict/merge_params.json, `adduct_weights`, fitted on its tier 2), DEFAULT_ADDUCT_WEIGHT
    for an adduct outside it.
A candidate whose SMILES RDKit cannot parse has no cosine (NaN), and is counted, and so has every candidate of a molecule
none of whose spectra has a finite embedding (stage.py scores such a molecule by combiner.NO_COSINE_RULE); a run in which no candidate
of a molecule with spectra gets a finite cosine raises. Each distinct competition key is fingerprinted and embedded once
however many molecules hold it.

torch and RDKit are imported only by this module and model.py, featurise.py and fingerprint.py, and only when the ranker
runs: the formula-only set needs neither.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from pipeline.isomer_rank import BUILD, FINAL30, INPUTS, RANKER_DIR, shipped_ranker_file  # noqa: E402

CHECKPOINT_NAME = FINAL30  # the archived checkpoint's name: `install`'s default
CHECKPOINT = RANKER_DIR / shipped_ranker_file()  # the checkpoint the shipped ranker set was fitted with
RANKER_OUT = BUILD / "ranker"  # where install copies a checkpoint: this checkout's build/ (the stage reads RANKER_DIR, the shared one)
SOURCE_CHECKPOINT = INPUTS / "ranker" / "checkpoints" / "final30" / "best.pt"  # the archive's (legacy-pipeline/results/ranker/final30.json)
RECORD_FILE = "record.json"  # final30.pt's record; another checkpoint's is <stem>.record.json (record_file)


def record_file(name: str) -> str:
    """The install record's file name of the checkpoint `name` in RANKER_DIR."""
    return RECORD_FILE if name == CHECKPOINT_NAME else f"{Path(name).stem}.record.json"
# the archive's adduct weights (legacy-pipeline/predict/merge_params.json: adduct_weights, default_adduct_weight;
# "results/merge/experiments.json, secondary.S1.weights", fitted on its tier 2). Kept untouched as `"legacy"`.
ADDUCT_WEIGHTS = {"[M+H]+": 1.0, "[M-H]-": 1.0, "[M+NH4]+": 0.4, "[M+CH2O2-H]-": 0.3, "[M-2H2O+H]+": 0.3, "[M+Na]+": 0.2, "[M+K]+": 0.2,
                  "[M+Cl]-": 0.2, "[M-H2O+H]+": 0.2, "[M-H2O-H]-": 0.2}
# Formate-fair preset for multi-polarity rankers explicitly trained on [M+CH2O2-H]- (e.g. Ranker-v2 Arm A):
# raises [M+CH2O2-H]- from 0.3 to 1.0, matching [M+H]+ and [M-H]- while leaving all other adducts identical.
ADDUCT_WEIGHTS_FORMATE_EQUAL = {**ADDUCT_WEIGHTS, "[M+CH2O2-H]-": 1.0}
# Multi-adduct preset for Ranker-v2 v2 (trained with balanced real-library sampling across Na/K/NH4/water-loss/Cl + formate):
ADDUCT_WEIGHTS_MULTI_ADDUCT = {
    "[M+H]+": 1.0, "[M-H]-": 1.0, "[M+CH2O2-H]-": 1.0, "[M+NH4]+": 0.6,
    "[M+Na]+": 0.5, "[M+K]+": 0.4, "[M-H2O+H]+": 0.5, "[M-2H2O+H]+": 0.4,
    "[M+Cl]-": 0.5, "[M-H2O-H]-": 0.4,
}
ADDUCT_WEIGHTS_TABLES = {
    "legacy": ADDUCT_WEIGHTS,
    "formate_equal": ADDUCT_WEIGHTS_FORMATE_EQUAL,
    "multi_adduct": ADDUCT_WEIGHTS_MULTI_ADDUCT,
}
DEFAULT_ADDUCT_WEIGHT = 1.0
MULTISPEC_POOL_MODES: tuple[str, ...] = ("linear", "lse_v1")
LSE_V1_TAUS: dict[str, float] = {
    "ens4": 0.10,
    "flare_v1": 0.15,
    "flare_v2": 0.10,
    "anacross": 1.0,
}
LSE_V1_ADDUCT_WEIGHTS = "formate_equal"
LSE_V1_UNKNOWN_ADDUCT_WEIGHT = 0.5  # matches eval_up16_physics_v2.py; linear keeps DEFAULT_ADDUCT_WEIGHT (1.0)


def lse_v1_params(mode: str | None) -> dict[str, object]:
    """Resolve per-channel multi-spectrum pooling parameters from `multispec_pool_mode`.

    Single source of truth shared across known-candidate and generated-candidate scoring paths.
    Default `"linear"` (or `None`) keeps all taus `None`, adduct weights `None` (caller legacy),
    and unknown-adduct default `1.0` (`DEFAULT_ADDUCT_WEIGHT`) for 100% bit-exact OFF parity.
    """
    mp = str(mode or "linear")
    if mp not in MULTISPEC_POOL_MODES:
        raise ValueError(f"multispec_pool_mode {mode!r}: expected one of {MULTISPEC_POOL_MODES}")
    if mp == "lse_v1":
        return {
            "mode": mp,
            "active": True,
            "ens4_tau": float(LSE_V1_TAUS["ens4"]),
            "flare_v1_tau": float(LSE_V1_TAUS["flare_v1"]),
            "flare_v2_tau": float(LSE_V1_TAUS["flare_v2"]),
            "anacross_tau": float(LSE_V1_TAUS["anacross"]),
            "adduct_weights": LSE_V1_ADDUCT_WEIGHTS,
            "unknown_adduct_weight": float(LSE_V1_UNKNOWN_ADDUCT_WEIGHT),
        }
    return {
        "mode": "linear",
        "active": False,
        "ens4_tau": None,
        "flare_v1_tau": None,
        "flare_v2_tau": None,
        "anacross_tau": None,
        "adduct_weights": None,
        "unknown_adduct_weight": float(DEFAULT_ADDUCT_WEIGHT),
    }
SPECTRUM_BATCH = 128  # the archive's embed_queries
STRUCTURE_BATCH = 4096  # the archive's embed_structures
CUDA_SPECTRA_FLUSH = 2048  # max spectra buffered on GPU before host copy
CUDA_STRUCTURE_FLUSH = 32768  # max structure embeddings buffered on GPU before host copy (~128 MB fp32)
KEYS_PER_CHUNK = 1 << 16  # distinct keys fingerprinted and embedded at a time
COMBINE_RULE = ("the adduct-weighted mean over the molecule's query spectra with peaks (all of them when none has a peak) of the cosine between the "
                "spectrum's embedding (float32) and the candidate's (float32, rounded through float16): sum(w * cos) / sum(w) in float32, the spectra in order; "
                "with the pooling `capped`, sum(w * cos) / max(sum(w), 1)")


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cpus() -> int:
    """The CPUs this process may use."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def resolve_adduct_weights(table: str | dict | None = None) -> dict[str, float]:
    """Resolve an adduct-weight table from None (default `"legacy"`), a preset name in ADDUCT_WEIGHTS_TABLES, or a dict."""
    if table is None:
        return ADDUCT_WEIGHTS
    if isinstance(table, str):
        if table not in ADDUCT_WEIGHTS_TABLES:
            raise ValueError(f"unknown adduct_weights preset {table!r}; choose from {sorted(ADDUCT_WEIGHTS_TABLES)}")
        return ADDUCT_WEIGHTS_TABLES[table]
    if isinstance(table, dict):
        return table
    raise TypeError(f"adduct_weights table must be a preset name, dict, or None, not {type(table).__name__}")


def adduct_weights(adducts, table: str | dict | None = None, default: float = DEFAULT_ADDUCT_WEIGHT) -> np.ndarray:
    """(n,) float32: each spectrum's weight by its adduct."""
    resolved = resolve_adduct_weights(table)
    return np.array([float(resolved.get(a, default)) for a in adducts], np.float32)


def weighted_mean(sims: np.ndarray, w: np.ndarray, capped: bool = False) -> np.ndarray:
    """(rows,) float64 from (spectra, rows) float32 cosines and (spectra,) float32 weights: sum(w * cos) / sum(w) in
    float32, the spectra added in order (an elementwise sum, so the result does not depend on how the matrix was laid
    out; the archive's `w @ cos` through BLAS agrees within one float32 step). `capped` (the pooling `capped`,
    scorers.POOLINGS) divides by the larger of sum(w) and 1: spectra whose weights sum to less than 1 keep their weight."""
    sims = np.asarray(sims, np.float32)
    w = np.asarray(w, np.float32)
    acc = np.zeros(sims.shape[1], np.float32)
    for j in range(len(w)):
        acc += w[j] * sims[j]
    den = w.sum(dtype=np.float32)
    if capped:
        den = np.maximum(den, np.float32(1.0))
    return (acc / den).astype(np.float32).astype(np.float64)


def weighted_lse(sims: np.ndarray, w: np.ndarray, tau: float) -> np.ndarray:
    """(rows,) float64 NaN-safe weighted LogSumExp across spectra: `tau * log(sum_s w_eff[s] * exp(x_s / tau))`.

    Strictly spectrum-side weights `w >= 0` (zero candidate dependence). Exact identities:
      - single finite spectrum -> returns that spectrum's score unchanged;
      - all-zero finite spectra -> returns exact `0.0` (preserves `P3 blind == 0.0`);
      - `tau -> inf` approaches `weighted_mean`; `tau -> 0+` approaches `max` over positive-weight spectra.
    """
    tau_f = float(tau)
    if not np.isfinite(tau_f) or tau_f <= 0.0:
        raise ValueError(f"weighted_lse requires finite tau > 0, got {tau!r}")
    mat = np.asarray(sims, np.float64)
    if mat.ndim != 2:
        raise ValueError(f"weighted_lse expects 2D (spectra, rows) array, got shape {mat.shape}")
    n_s, n_r = mat.shape
    if n_r == 0:
        return np.zeros(0, dtype=np.float64)
    w_a = np.maximum(np.asarray(w, np.float64), 0.0)
    if len(w_a) != n_s:
        raise ValueError(f"weighted_lse weight length {len(w_a)} != spectra rows {n_s}")
    if n_s == 0 or float(w_a.sum()) <= 0.0:
        return np.full(n_r, np.nan, dtype=np.float64)
    if n_s == 1:
        return mat[0].astype(np.float64, copy=True)

    fin = np.isfinite(mat) & (w_a[:, None] > 0.0)
    w_mat = np.where(fin, w_a[:, None], 0.0)
    w_sum = w_mat.sum(axis=0)
    has_any = w_sum > 0.0
    if not has_any.any():
        return np.full(n_r, np.nan, dtype=np.float64)
    w_eff = np.where(has_any[None, :], w_mat / np.where(has_any[None, :], w_sum[None, :], 1.0), 0.0)
    scaled = np.where(fin, mat / tau_f, -np.inf)
    mx = np.where(has_any, np.max(scaled, axis=0), 0.0)
    ex = np.where(fin, w_eff * np.exp(np.clip(scaled - mx[None, :], -500.0, 0.0)), 0.0)
    s_ex = ex.sum(axis=0)
    out = np.where(has_any & (s_ex > 0.0), tau_f * (mx + np.log(np.maximum(s_ex, 1e-300))), np.nan)
    all_zero = has_any & np.all(np.where(fin, mat == 0.0, True), axis=0)
    if all_zero.any():
        out = np.where(all_zero, 0.0, out)
    return out


def used_spectra(has_peaks: np.ndarray, finite: np.ndarray | None = None) -> np.ndarray:
    """Of one molecule's spectra, those the cosine is read over: of those whose embedding is finite (`finite`; all
    when None), the ones with peaks, or all of them when none has a peak; none when no embedding is finite."""
    has_peaks = np.asarray(has_peaks, bool)
    ok = np.ones(len(has_peaks), bool) if finite is None else np.asarray(finite, bool)
    with_peaks = has_peaks & ok
    return with_peaks if with_peaks.any() else ok


def resolve_device(device: str | None = "auto") -> str:
    """Resolve inference device: `"auto"` (or None) selects `"cuda"` when CUDA is available, else `"cpu"`.
    Explicit `"cuda"` / `"cuda:<idx>"` raises if CUDA is unavailable."""
    if device == "cpu":
        return "cpu"
    import torch
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    dev = str(device)
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"contrastive ranker requested device={dev!r}, but CUDA is not available")
    return dev


class Ranker:
    """The checkpoint, loaded for inference on `device` (`"auto"` chooses CUDA when available, else CPU with `threads`
    torch threads; TF32 and autocast are disabled on CUDA for tight GPU-CPU numerical parity)."""

    def __init__(self, path=CHECKPOINT, threads: int | None = None, expected_sha256: str | None = None, log=print, device: str = "auto"):
        import torch
        from pipeline.isomer_rank.model import PairModel
        t0 = time.time()
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path}: no ranker checkpoint; copy it with `pipeline/isomer_rank/contrastive.py install`")
        self.sha256 = sha256(self.path)
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError(f"{self.path} has SHA-256 {self.sha256[:12]}..., the weights were fitted on the cosines of {expected_sha256[:12]}...")
        self.threads = int(threads or cpus())
        torch.set_num_threads(self.threads)
        self.device = resolve_device(device)
        self._is_cuda = torch.device(self.device).type == "cuda"
        if self._is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.model, self.record = PairModel.load(self.path, self.device)
        self.structure_kind = self.model.structure_kind
        self.strip_stereo = bool(self.model.strip_stereo)
        self.instrument_vocab_size = int(self.model.instrument_vocab_size)
        self.use_simulated_inst_token = bool(self.model.use_simulated_inst_token)
        self.calibration = self.record.get("calibration")
        from pipeline.isomer_rank.featurise import INTENSITY_TRANSFORMS
        top_it = self.record.get("intensity_transform")
        cfg_it = (self.record.get("config") or {}).get("intensity_transform")
        if top_it is not None and cfg_it is not None and top_it != cfg_it:
            raise ValueError(f"{self.path}: conflicting intensity_transform metadata ({top_it!r} vs config {cfg_it!r})")
        raw_it = top_it if top_it is not None else cfg_it
        if raw_it is None:
            self.intensity_transform = "linear"
        else:
            if not isinstance(raw_it, str) or raw_it not in INTENSITY_TRANSFORMS:
                raise ValueError(f"{self.path}: unknown intensity_transform {raw_it!r}")
            self.intensity_transform = raw_it
        self.seconds_to_load = round(time.time() - t0, 2)
        where = f"{self.device} ({torch.cuda.get_device_name(torch.device(self.device))})" if self._is_cuda else f"{self.threads} torch threads"
        stereo_tag = ", strip_stereo=True" if self.strip_stereo else ""
        log(f"  ranker {self.path.name} (SHA-256 {self.sha256[:12]}..., intensity={self.intensity_transform}{stereo_tag}): loaded in {self.seconds_to_load} s, {where}")

    def info(self) -> dict:
        r = self.record
        out = {"path": str(self.path), "sha256": self.sha256, "run": (r.get("config") or {}).get("run_name"), "condition_mode": r.get("condition_mode"),
               "use_instrument_token": r.get("use_instrument_token"),
               "instrument_vocab_size": self.instrument_vocab_size,
               "use_simulated_inst_token": self.use_simulated_inst_token,
               "strip_stereo": self.strip_stereo,
               "fourier_periods": r.get("fourier_periods"),
               "attention_mask_mode": self.model.attention_mask_mode,
               "structure_encoder": self.structure_kind,
               "intensity_transform": self.intensity_transform,
               "mixed_precision": self.model.mixed_precision,
               "precision": "float32 on CUDA (TF32 off, autocast off)" if self._is_cuda else "float32 on the CPU (autocast off)",
               "device": self.device, "threads": self.threads, "structure_digest": self.structure_digest()}
        if self.calibration is not None:
            out["calibration"] = self.calibration
        return out

    def structure_digest(self) -> str:
        """sha256 of the structure encoder's weights (the archive's ranker/embed.py structure_digest)."""
        h = hashlib.sha256()
        for name, t in sorted(self.model.structure_encoder.state_dict().items()):
            h.update(name.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def embed_spectra(
        self, mzs, its, precursors, adducts, instruments, energies,
        batch_size: int = SPECTRUM_BATCH,
        instrument_override: str | None = None,
    ) -> np.ndarray:
        """(n, d) float32 unit vectors of cleaned query spectra (the archive's ranker.score.embed_queries)."""
        import torch
        from pipeline.isomer_rank.featurise import apply_instrument_override, query_batch
        instruments = apply_instrument_override(instruments, instrument_override)
        if not len(mzs):
            return np.zeros((0, self.model.spectrum_encoder.d_model), np.float32)
        if self._is_cuda:
            out, gpu_buf = [], []
            flush_rows = max(batch_size, CUDA_SPECTRA_FLUSH)
            buffered = 0
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                for i in range(0, len(mzs), batch_size):
                    s = slice(i, i + batch_size)
                    b = query_batch(mzs[s], its[s], precursors[s], adducts[s], instruments[s], energies[s],
                                    intensity_transform=self.intensity_transform)
                    vec = self.model.encode_spectra(b.to(self.device))
                    gpu_buf.append(vec)
                    buffered += len(vec)
                    if buffered >= flush_rows:
                        out.append(torch.cat(gpu_buf, dim=0).cpu().numpy())
                        gpu_buf.clear()
                        buffered = 0
                if gpu_buf:
                    out.append(torch.cat(gpu_buf, dim=0).cpu().numpy())
            return np.concatenate(out)
        out = []
        with torch.no_grad(), self.model.autocast(self.device):
            for i in range(0, len(mzs), batch_size):
                s = slice(i, i + batch_size)
                b = query_batch(mzs[s], its[s], precursors[s], adducts[s], instruments[s], energies[s],
                                intensity_transform=self.intensity_transform)
                out.append(self.model.encode_spectra(b.to(self.device)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.spectrum_encoder.d_model), np.float32)

    def embed_dense(self, dense: np.ndarray, batch_size: int = STRUCTURE_BATCH) -> np.ndarray:
        """(n, d) float32 structure embeddings of dense fingerprints, rounded through float16 (the archive's
        embed_structures, then its float16 file or RankerScorer.embed_fingerprints)."""
        import torch
        if len(dense) == 0:
            return np.zeros((0, self.model.spectrum_encoder.d_model), np.float32)
        if self._is_cuda:
            out = np.empty((len(dense), self.model.spectrum_encoder.d_model), np.float32)
            gpu_buf = []
            start = 0
            buffered = 0
            flush_rows = max(batch_size, CUDA_STRUCTURE_FLUSH)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                for i in range(0, len(dense), batch_size):
                    x = torch.from_numpy(dense[i:i + batch_size]).to(self.device)
                    vec = self.model.encode_structures(x)
                    gpu_buf.append(vec)
                    buffered += len(vec)
                    if buffered >= flush_rows:
                        arr = torch.cat(gpu_buf, dim=0).cpu().numpy()
                        out[start:start + len(arr)] = arr
                        start += len(arr)
                        gpu_buf.clear()
                        buffered = 0
                if gpu_buf:
                    arr = torch.cat(gpu_buf, dim=0).cpu().numpy()
                    out[start:start + len(arr)] = arr
            return out.astype(np.float16).astype(np.float32)
        out = np.empty((len(dense), self.model.spectrum_encoder.d_model), np.float32)
        with torch.no_grad(), self.model.autocast(self.device):
            for i in range(0, len(dense), batch_size):
                x = torch.from_numpy(dense[i:i + batch_size])
                out[i:i + len(x)] = self.model.encode_structures(x.to(self.device)).cpu().numpy()
        return out.astype(np.float16).astype(np.float32)


def query_inputs(spectra: dict) -> tuple:
    """The flat spectra of stage.read_spectra(..., ranker_columns=True) as embed_spectra's lists."""
    off = spectra["off"]
    mzs = [spectra["mz"][a:b] for a, b in zip(off[:-1], off[1:])]
    its = [spectra["it"][a:b] for a, b in zip(off[:-1], off[1:])]
    return mzs, its, list(spectra["precursor"]), list(spectra["adduct"]), list(spectra["instrument"]), list(spectra["energies"])


def cosines(ranker: Ranker, mol: np.ndarray, key_codes: np.ndarray, smiles_of_code, spectra: dict, n_molecules: int, weights: str | dict | None = None,
            processes: int | None = None, pairs: bool = False, blind: np.ndarray | None = None, keys_per_chunk: int = KEYS_PER_CHUNK,
            prefetch: bool = True, query_vectors: np.ndarray | None = None, log=print, pooling: str = "weighted-mean",
            strip_stereo: bool = False, instrument_override: str | None = None, lse_tau: float | None = None,
            default_adduct_weight: float | None = None) -> dict:
    """The contrastive cosine of every candidate row.

    mol            (n,) int64 molecule code of each row (0 .. n_molecules - 1)
    key_codes      (n,) int64 code of each row's competition key (0 .. k - 1, every code used; a key held by several
                   molecules has one code), so that each distinct key is fingerprinted and embedded once
    smiles_of_code callable: (codes array) -> their SMILES, in that order
    spectra        stage.read_spectra(..., ranker_columns=True): the molecules' cleaned query spectra, flat
    weights        the adduct-weight table (default ADDUCT_WEIGHTS)
    pairs          also return every (row, spectrum) cosine, float32, row by row, each row's in its molecule's spectrum
                   order (`pair_offsets`), over all of the molecule's spectra (the dev cache)
    blind          a (d,) vector: also return each row's cosine to it (the blind control's mean query embedding)
    query_vectors  the spectra's embeddings when already computed (in the order of `spectra`)
    pooling        how a molecule's spectra are pooled (scorers.POOLINGS): the weighted mean, or capped

    Returns {"cosine": (n,) float64 (NaN without a fingerprint), "query_vectors", "pair_cosine", "pair_offsets",
    "blind", "counts", "timing_s"}."""
    from pipeline.isomer_rank.featurise import validate_instrument_override
    from pipeline.isomer_rank.scorers import CAPPED, check_pooling
    inst_ov = validate_instrument_override(instrument_override)
    if query_vectors is not None and inst_ov is not None:
        raise ValueError(
            f"instrument_override={inst_ov!r} cannot be combined with precomputed query_vectors "
            "(embed spectra with instrument_override instead)"
        )
    capped = check_pooling(pooling) == CAPPED
    t0 = time.time()
    timing = {"embed_spectra": 0.0, "fingerprints_wait": 0.0, "embed_structures": 0.0, "cosines": 0.0}
    mol = np.asarray(mol, np.int64)
    key_codes = np.asarray(key_codes, np.int64)
    n = len(mol)
    processes = int(processes or cpus())
    # the spectra: embedded once; per molecule its spectra (in file order), the used ones and their weights
    smol = np.asarray(spectra["mol"], np.int64)
    if query_vectors is None:
        t1 = time.time()
        query_vectors = ranker.embed_spectra(*query_inputs(spectra), instrument_override=inst_ov)
        timing["embed_spectra"] = round(time.time() - t1, 2)
    q = np.asarray(query_vectors, np.float32)
    has_peaks = np.diff(spectra["off"]) > 0
    # a spectrum whose embedding is not finite is left out of its molecule's mean (and counted); none finite at all is
    # a broken checkpoint or broken inputs, never hidden behind the no-cosine rule
    finite = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, bool)
    if len(q) and not finite.any():
        raise RuntimeError(f"no query spectrum of {len(q):,} has a finite embedding: the checkpoint or its inputs are broken")
    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=n_molecules)
    first = np.r_[0, np.cumsum(per)]
    spec_of = [order[first[m]:first[m + 1]] for m in range(n_molecules)]
    eff_default_aw = (
        float(default_adduct_weight)
        if default_adduct_weight is not None
        else (LSE_V1_UNKNOWN_ADDUCT_WEIGHT if lse_tau is not None else DEFAULT_ADDUCT_WEIGHT)
    )
    w_all = adduct_weights(spectra["adduct"], weights, default=eff_default_aw)
    used_mask = [used_spectra(has_peaks[s], finite[s]) for s in spec_of]
    # the rows by key code
    k = int(key_codes.max()) + 1 if n else 0
    by_code = np.argsort(key_codes, kind="stable")
    code_start = np.searchsorted(key_codes[by_code], np.arange(k + 1))
    out = np.full(n, np.nan)
    pair_cos = pair_off = None
    if pairs:
        pair_off = np.r_[0, np.cumsum(per[mol])].astype(np.int64)
        pair_cos = np.full(int(pair_off[-1]), np.nan, np.float32)
    blind_out = np.full(n, np.nan, np.float32) if blind is not None else None
    bvec = None if blind is None else np.asarray(blind, np.float32)
    counts = {"rows": n, "distinct_keys": k, "spectra": int(len(smol)), "spectra_used": int(sum(int(u.sum()) for u in used_mask)),
              "spectra_without_peaks": int((~has_peaks).sum()), "spectra_without_a_finite_embedding": int((~finite).sum()), "no_fingerprint": 0,
              "structures_without_a_finite_embedding": 0, "chunks": 0}
    chunks = [(a, min(a + keys_per_chunk, k)) for a in range(0, k, keys_per_chunk)]
    eff_strip_stereo = bool(getattr(ranker, "strip_stereo", False)) or bool(strip_stereo)
    ov_str = f", instrument_override={inst_ov}" if inst_ov is not None else ""
    log(f"  contrastive: {len(smol):,} query spectra embedded ({timing['embed_spectra']} s); {n:,} candidates, {k:,} distinct keys in {len(chunks)} chunks, "
        f"{processes} fingerprint processes (strip_stereo={eff_strip_stereo}{ov_str})")
    from pipeline.isomer_rank.fingerprint import HybridWorkers, Workers
    worker_cls = HybridWorkers if getattr(ranker, "structure_kind", "fingerprint") == "hybrid" else Workers
    with worker_cls(processes, strip_stereo=eff_strip_stereo) as workers:
        pending = workers.submit(list(smiles_of_code(np.arange(*chunks[0])))) if chunks else None
        for ci, (a, b) in enumerate(chunks):
            t1 = time.time()
            fps = pending.get()
            timing["fingerprints_wait"] += time.time() - t1
            if prefetch and ci + 1 < len(chunks):
                pending = workers.submit(list(smiles_of_code(np.arange(*chunks[ci + 1]))))
            t1 = time.time()
            emb = np.empty((b - a, ranker.model.spectrum_encoder.d_model), np.float32)
            for s in range(0, len(fps), STRUCTURE_BATCH * 4):
                e = min(s + STRUCTURE_BATCH * 4, len(fps))
                emb[s:e] = ranker.embed_dense(fps.dense(s, e))
            counts["structures_without_a_finite_embedding"] += int((fps.ok & ~np.isfinite(emb).all(axis=1)).sum())
            emb[~fps.ok] = np.nan
            timing["embed_structures"] += time.time() - t1
            t1 = time.time()
            counts["no_fingerprint"] += int((~fps.ok).sum())
            rows = by_code[code_start[a]:code_start[b]]
            rows = rows[np.argsort(mol[rows], kind="stable")]
            if blind_out is not None:
                blind_out[rows] = emb[key_codes[rows] - a] @ bvec
            seg = np.flatnonzero(np.r_[True, mol[rows][1:] != mol[rows][:-1]]) if len(rows) else np.zeros(0, np.int64)
            for lo, hi in zip(seg, np.r_[seg[1:], len(rows)]):
                r = rows[lo:hi]
                m = int(mol[r[0]])
                if not len(spec_of[m]):
                    continue
                sims_all = q[spec_of[m]] @ emb[key_codes[r] - a].T  # (the molecule's spectra, rows) float32
                if pairs:
                    pos = pair_off[r][None, :] + np.arange(len(spec_of[m]))[:, None]
                    pair_cos[pos] = sims_all
                use = used_mask[m]
                if use.any():  # none: no spectrum of the molecule has a finite embedding; its rows keep NaN
                    if lse_tau is not None:
                        out[r] = weighted_lse(sims_all[use], w_all[spec_of[m]][use], float(lse_tau))
                    else:
                        out[r] = weighted_mean(sims_all[use], w_all[spec_of[m]][use], capped)
            timing["cosines"] += time.time() - t1
            counts["chunks"] += 1
            if not prefetch and ci + 1 < len(chunks):
                pending = workers.submit(list(smiles_of_code(np.arange(*chunks[ci + 1]))))
            if (ci + 1) % 20 == 0 or ci + 1 == len(chunks):
                log(f"    {b:,} of {k:,} keys ({time.time() - t0:.0f} s: fingerprints waited {timing['fingerprints_wait']:.0f} s, "
                    f"structures {timing['embed_structures']:.0f} s, cosines {timing['cosines']:.0f} s)")
    timing = {key: round(v, 2) for key, v in timing.items()}
    timing["total"] = round(time.time() - t0, 2)
    counts["rows_without_cosine"] = int(np.isnan(out).sum())
    read = np.zeros(n_molecules, bool)
    read[[m for m in range(n_molecules) if used_mask[m].any()]] = True
    if n and read[mol].any() and np.isnan(out[read[mol]]).all():
        raise RuntimeError(f"no candidate of {n:,} has a finite cosine although their molecules have spectra: the checkpoint or RDKit is broken")
    return {"cosine": out, "query_vectors": q, "pair_cosine": pair_cos, "pair_offsets": pair_off, "blind": blind_out, "counts": counts, "timing_s": timing}


def cosines_of_several(rankers: list, mol: np.ndarray, key_codes: np.ndarray, smiles_of_code, spectra: dict, n_molecules: int, weights: str | dict | None = None,
                       processes: int | None = None, keys_per_chunk: int = KEYS_PER_CHUNK, log=print, pooling: str = "weighted-mean",
                       strip_stereo: bool = False, instrument_override: str | None = None, lse_tau: float | None = None,
                       default_adduct_weight: float | None = None) -> list[dict]:
    """`cosines` (without the pairs and the blind control) for several checkpoints at once: each chunk of distinct keys
    is fingerprinted once and embedded by each checkpoint in turn (the fingerprints do not depend on the checkpoint), so
    that a set of several checkpoints pays for the fingerprints once. Each checkpoint's cosines are those `cosines` gives
    it alone, bit for bit (the same arithmetic in the same order). Returns one {"cosine", "counts", "timing_s"} per
    checkpoint, in the order of `rankers`."""
    from pipeline.isomer_rank.featurise import validate_instrument_override
    from pipeline.isomer_rank.scorers import CAPPED, check_pooling
    inst_ov = validate_instrument_override(instrument_override)
    capped = check_pooling(pooling) == CAPPED
    t0 = time.time()
    mol = np.asarray(mol, np.int64)
    key_codes = np.asarray(key_codes, np.int64)
    n = len(mol)
    processes = int(processes or cpus())
    smol = np.asarray(spectra["mol"], np.int64)
    has_peaks = np.diff(spectra["off"]) > 0
    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=n_molecules)
    first = np.r_[0, np.cumsum(per)]
    spec_of = [order[first[m]:first[m + 1]] for m in range(n_molecules)]
    eff_default_aw = (
        float(default_adduct_weight)
        if default_adduct_weight is not None
        else (LSE_V1_UNKNOWN_ADDUCT_WEIGHT if lse_tau is not None else DEFAULT_ADDUCT_WEIGHT)
    )
    w_all = adduct_weights(spectra["adduct"], weights, default=eff_default_aw)
    each = []
    for r in rankers:
        t1 = time.time()
        q = np.asarray(r.embed_spectra(*query_inputs(spectra), instrument_override=inst_ov), np.float32)
        finite = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, bool)
        if len(q) and not finite.any():
            raise RuntimeError(f"no query spectrum of {len(q):,} has a finite embedding under {r.path.name}: the checkpoint or its inputs are broken")
        each.append({"q": q, "used": [used_spectra(has_peaks[sp], finite[sp]) for sp in spec_of], "out": np.full(n, np.nan),
                     "timing": {"embed_spectra": round(time.time() - t1, 2), "fingerprints_wait": 0.0, "embed_structures": 0.0, "cosines": 0.0},
                     "counts": {"rows": n, "spectra": int(len(smol)), "spectra_without_a_finite_embedding": int((~finite).sum()), "no_fingerprint": 0,
                                "structures_without_a_finite_embedding": 0, "chunks": 0}})
    k = int(key_codes.max()) + 1 if n else 0
    by_code = np.argsort(key_codes, kind="stable")
    code_start = np.searchsorted(key_codes[by_code], np.arange(k + 1))
    chunks = [(a, min(a + keys_per_chunk, k)) for a in range(0, k, keys_per_chunk)]
    ov_str = f", instrument_override={inst_ov}" if inst_ov is not None else ""
    log(f"  contrastive: {len(rankers)} checkpoints, {n:,} candidates, {k:,} distinct keys in {len(chunks)} chunks fingerprinted once, {processes} fingerprint processes{ov_str}")
    total_wait = 0.0
    from pipeline.isomer_rank.fingerprint import HybridWorkers, Workers
    eff_strips = [bool(getattr(r, "strip_stereo", False)) or bool(strip_stereo) for r in rankers]
    groups: dict[bool, list[int]] = {}
    for idx_r, ss in enumerate(eff_strips):
        groups.setdefault(ss, []).append(idx_r)
    for ss, group_indices in groups.items():
        group_rankers = [rankers[i] for i in group_indices]
        group_each = [each[i] for i in group_indices]
        log(f"  contrastive group (strip_stereo={ss}{ov_str}): {[r.path.name for r in group_rankers]}")
        any_hybrid = any(getattr(r, "structure_kind", "fingerprint") == "hybrid" for r in group_rankers)
        worker_cls = HybridWorkers if any_hybrid else Workers
        group_wait = 0.0
        with worker_cls(processes, strip_stereo=ss) as workers:
            pending = workers.submit(list(smiles_of_code(np.arange(*chunks[0])))) if chunks else None
            for ci, (a, b) in enumerate(chunks):
                t1 = time.time()
                fps = pending.get()
                group_wait += time.time() - t1
                if ci + 1 < len(chunks):
                    pending = workers.submit(list(smiles_of_code(np.arange(*chunks[ci + 1]))))
                rows = by_code[code_start[a]:code_start[b]]
                rows = rows[np.argsort(mol[rows], kind="stable")]
                seg = np.flatnonzero(np.r_[True, mol[rows][1:] != mol[rows][:-1]]) if len(rows) else np.zeros(0, np.int64)
                for r, e in zip(group_rankers, group_each):
                    t1 = time.time()
                    is_hyb = getattr(r, "structure_kind", "fingerprint") == "hybrid"
                    emb = np.empty((b - a, r.model.spectrum_encoder.d_model), np.float32)
                    for s0 in range(0, len(fps), STRUCTURE_BATCH * 4):
                        s1 = min(s0 + STRUCTURE_BATCH * 4, len(fps))
                        dense_blk = fps.dense(s0, s1) if (is_hyb or not any_hybrid) else fps.dense_r2(s0, s1)
                        emb[s0:s1] = r.embed_dense(dense_blk)
                    e["counts"]["structures_without_a_finite_embedding"] += int((fps.ok & ~np.isfinite(emb).all(axis=1)).sum())
                    emb[~fps.ok] = np.nan
                    e["timing"]["embed_structures"] += time.time() - t1
                    t1 = time.time()
                    e["counts"]["no_fingerprint"] += int((~fps.ok).sum())
                    for lo, hi in zip(seg, np.r_[seg[1:], len(rows)]):
                        rr = rows[lo:hi]
                        m = int(mol[rr[0]])
                        if not len(spec_of[m]):
                            continue
                        use = e["used"][m]
                        if use.any():
                            sims_all = e["q"][spec_of[m]] @ emb[key_codes[rr] - a].T
                            if lse_tau is not None:
                                e["out"][rr] = weighted_lse(sims_all[use], w_all[spec_of[m]][use], float(lse_tau))
                            else:
                                e["out"][rr] = weighted_mean(sims_all[use], w_all[spec_of[m]][use], capped)
                    e["timing"]["cosines"] += time.time() - t1
                    e["counts"]["chunks"] += 1
        for e in group_each:
            e["timing"]["fingerprints_wait"] = group_wait
        total_wait += group_wait
    out = []
    for r, e in zip(rankers, each):
        read = np.array([u.any() for u in e["used"]], bool)
        if n and read[mol].any() and np.isnan(e["out"][read[mol]]).all():
            raise RuntimeError(f"no candidate of {n:,} has a finite cosine under {r.path.name} although their molecules have spectra")
        e["counts"]["rows_without_cosine"] = int(np.isnan(e["out"]).sum())
        out.append({"cosine": e["out"], "query_vectors": e["q"], "counts": e["counts"], "timing_s": {key: round(v, 2) for key, v in e["timing"].items()}})
    log(f"  contrastive: {len(rankers)} checkpoints in {time.time() - t0:.0f} s (fingerprints waited {total_wait:.0f} s, shared)")
    return out


# ------------------------------------------------------------------------------------------------------ the install

def install(source=SOURCE_CHECKPOINT, directory=RANKER_OUT, log=print, name: str = CHECKPOINT_NAME) -> dict:
    """Copy a checkpoint to `directory`/`name` (the archived final30 by default; a copy, never a link) and write its
    record (record_file(name)): the source and the copy's SHA-256 (equal), the size, the checkpoint's configuration and
    its tensors, and why no slimmer weights-only file is written."""
    import torch
    source, directory = Path(source), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / name
    record = directory / record_file(name)
    record.unlink(missing_ok=True)
    t0 = time.time()
    src_hash = sha256(source)
    if not dst.exists() or sha256(dst) != src_hash:
        shutil.copyfile(source, dst)
    dst_hash = sha256(dst)
    if dst_hash != src_hash or dst.is_symlink():
        raise RuntimeError(f"{dst} is not a byte-for-byte copy of {source}")
    ckpt = torch.load(dst, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"]
    tensor_bytes = sum(v.numel() * v.element_size() for v in sd.values())
    ranker = Ranker(dst, threads=1, log=log, device="cpu")
    rec = {"what": f"the contrastive ranker {Path(name).stem}, copied for inference (pipeline/isomer_rank/contrastive.py install)",
           "source": {"path": str(source), "sha256": src_hash, "bytes": source.stat().st_size},
           "copy": {"path": str(dst), "sha256": dst_hash, "bytes": dst.stat().st_size},
           "weights_only_load": True, "strict_load": True,
           "config": {**{k: ckpt[k] for k in ("backbone_args", "condition_mode", "use_instrument_token", "fourier_periods", "structure_encoder")},
                      "intensity_transform": ranker.intensity_transform,
                      "strip_stereo": ranker.strip_stereo,
                      "instrument_vocab_size": ranker.instrument_vocab_size,
                      "use_simulated_inst_token": ranker.use_simulated_inst_token},
           "training": {k: ckpt["config"].get(k) for k in ("preset", "run_name", "regime", "mixed_precision", "temperature", "epochs", "exclude_keys")},
           "extra": ckpt.get("extra"),
           "tensors": {"count": len(sd), "bytes": tensor_bytes, "dtypes": sorted({str(v.dtype) for v in sd.values()})},
           "structure_digest": ranker.structure_digest(),
           "slimmer_file": ("not written: the file is the state dict's float32 tensors ({:,} bytes) and a few kilobytes of configuration; a smaller "
                            "file would need another precision, which is not the archive's arithmetic").format(tensor_bytes),
           "seconds": round(time.time() - t0, 1)}
    record.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"installed {dst} ({dst.stat().st_size:,} bytes, SHA-256 {dst_hash}); {record}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("install",))
    ap.add_argument("--source", default=str(SOURCE_CHECKPOINT))
    ap.add_argument("--directory", default=str(RANKER_OUT))
    ap.add_argument("--name", default=CHECKPOINT_NAME, help="the copy's file name (default %(default)s)")
    a = ap.parse_args()
    install(a.source, a.directory, name=a.name)


if __name__ == "__main__":
    main()
