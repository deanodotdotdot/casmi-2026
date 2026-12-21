"""Stage 1 GPU trainer and Stage 0 GPU timing/profiling trial for TrainableGLACIER.

Features:
- Full GPU `spectrum_loss` on `masses.device` (float32, zero-mass guard, valid_pos gradient path,
  optional precursor cut `<= precursor - 1.5 Da` vs full cleaned target `<= precursor + 0.05 Da`).
- Size-bucketed batching up to 100 heavy atoms with adaptive batch sizes on large molecules (61..100).
- On-the-fly CPU DataLoader Graphormer featurization with bounded per-worker LRU cache (uint8 edge_input).
- Optional compact precomputed fragment bitmask cache (`--frag-cache`) if Stage 0 profiling justifies it.
- Training draw weights capping `enveda-180` share (`--timstof-share`) and upsampling C,H,O-only / NP libs.
- Validation-split-only (`split == "val"`) checkpoint selection (NEVER touches any gate group).
- Exact resume (`--resume`), mild weight decay (`1e-4`), linear warmup + cosine decay, gradient clipping.
- `--profile` mode for Stage 0's Colab GPU timing & `_dag.unique_rows` bottleneck trial.

Usage:
  # Stage 0 GPU timing trial:
  python -I pipeline/results/simulator_timstof/scripts/train.py --name stage0_trial --profile --device cuda

  # Stage 1 training (Arm 1 / Arm 2 / Arm 3):
  python -I pipeline/results/simulator_timstof/scripts/train.py --name arm1 --steps 15000 --batch 32 --device cuda
  python -I pipeline/results/simulator_timstof/scripts/train.py --name arm2 --losses H2O 2H2O --steps 15000 --batch 32 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    GATE_PARAM_NAMES,
    INTEN_INSTRUMENTS,
    VALID_GATE_TYPES,
    TrainableGLACIER,
    features_of,
    merged,
    pack_fragments_bitmask,
    prepare,
    to_device,
    unpack_fragments_bitmask,
)
from pipeline.paths import lock  # noqa: E402

NUM_BINS = C.GLACIER_NUM_BINS
UPPER = C.GLACIER_UPPER_LIMIT
SCALE = C.GLACIER_SCALE
MAX_PEAKS = C.FULL_TOP  # 100

# Heavy-atom size buckets: (max_atoms_inclusive, batch_scale_divisor)
SIZE_BUCKETS: tuple[tuple[int, int], ...] = (
    (25, 1),
    (35, 1),
    (45, 1),
    (60, 1),
    (75, 2),
    (100, 4),
)

NP_LIBS = frozenset({
    "enveda-np-examples",
    "tims_bench:plant_spikein_lib",
    "boku_flavonoids",
    "mona_natural_products:BEH_C18_Natural_Products_Pos",
    "mona_natural_products:VF-NPL-QE",
    "mona_natural_products:VF-NPL-QTOF",
    "massbank_2026.03",
    "mona",
    "massbank",
    "riken",
    "pluskal_ms2",
    "msdial",
})


def bucket_of(heavy_atoms: np.ndarray) -> np.ndarray:
    b = np.full(len(heavy_atoms), len(SIZE_BUCKETS) - 1, dtype=np.int32)
    for idx in range(len(SIZE_BUCKETS) - 1, -1, -1):
        b[heavy_atoms <= SIZE_BUCKETS[idx][0]] = idx
    return b


INVALID_SCORE_SENTINEL = -1e8


def microbatch_loss_scale(
    batch_size: int,
    base_batch: int,
    grad_accum: int = 1,
    enabled: bool = True,
) -> float:
    """Scale factor for a mean-reduced microbatch loss so every sample receives equal gradient weight `1 / (base_batch * grad_accum)`.

    When `enabled=True`, multiplying a batch-mean loss `(1 / B) * sum_i L_i` by `B / (base_batch * grad_accum)`
    eliminates the unintended `2x`/`4x` optimizer up-weighting of large-molecule size buckets (`base // 2`, `base // 4`).
    When `enabled=False` (legacy), returns `1.0 / grad_accum`.
    """
    bb = int(base_batch)
    ga = int(grad_accum)
    if bb <= 0:
        raise ValueError(f"base_batch must be > 0, got {base_batch}")
    if ga <= 0:
        raise ValueError(f"grad_accum must be > 0, got {grad_accum}")
    if not enabled:
        return 1.0 / float(ga)
    return float(max(0, int(batch_size))) / float(bb * ga)


def effective_bucket_weights(
    batches: list[np.ndarray],
    heavy_atoms_all: np.ndarray,
    base_batch: int,
    buckets: tuple[tuple[int, int], ...] = SIZE_BUCKETS,
    scale_microbatch: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute per-size-bucket batch/sample counts and effective per-sample gradient weight relative to a full `base_batch`."""
    ha_arr = np.asarray(heavy_atoms_all)
    n_b = len(buckets)
    b_cnt = [0] * n_b
    s_cnt = [0] * n_b
    scale_sum = [0.0] * n_b
    for mb in batches:
        n_mb = len(mb)
        if n_mb == 0:
            continue
        mx = int(ha_arr[mb].max())
        k = n_b - 1
        for idx, (cap, _) in enumerate(buckets):
            if mx <= cap:
                k = idx
                break
        sc = microbatch_loss_scale(n_mb, base_batch, grad_accum=1, enabled=scale_microbatch)
        b_cnt[k] += 1
        s_cnt[k] += n_mb
        scale_sum[k] += sc

    out: dict[str, dict[str, float]] = {}
    prev_cap = 0
    for k, (cap, div) in enumerate(buckets):
        label = f"{prev_cap + 1}-{cap}"
        prev_cap = cap
        nb = b_cnt[k]
        ns = s_cnt[k]
        if nb == 0 or ns == 0:
            continue
        out[label] = {
            "divisor": int(div),
            "n_batches": int(nb),
            "n_samples": int(ns),
            "mean_batch_size": round(float(ns) / float(nb), 3),
            "mean_loss_scale": round(scale_sum[k] / float(nb), 4),
            "effective_weight_per_sample": round(float(base_batch) * scale_sum[k] / float(ns), 4),
        }
    return out


def compute_balanced_score(
    env_ct: float,
    oth_ct: float,
    cho_ct: float,
    fallback: float,
    weights: tuple[float, float, float] = (0.45, 0.40, 0.15),
) -> float:
    """Weighted validation selection score across enveda-180, other libraries, and C,H,O-only subsets."""
    vals = (float(env_ct), float(oth_ct), float(cho_ct))
    ws = tuple(float(w) for w in weights)
    if len(ws) != 3 or any((not math.isfinite(w)) or w < 0.0 for w in ws) or sum(ws) <= 0.0:
        raise ValueError(f"selection weights must be 3 finite non-negative numbers with positive sum, got {weights}")
    if all(np.isfinite(v) for v in vals):
        tot_w = sum(ws)
        return float(sum(w * v for w, v in zip(ws, vals)) / tot_w)
    return float(fallback) if np.isfinite(fallback) else -1e9


class SelectionSmoother:
    """Rolling-mean validation metric smoother (`window >= 1`) to damp single-eval noise spikes."""

    def __init__(self, window: int = 2, history: list[float] | None = None):
        self.window = max(1, int(window))
        self.history: list[float] = [
            float(x)
            for x in (history or [])
            if x is not None and np.isfinite(float(x)) and float(x) > INVALID_SCORE_SENTINEL
        ]

    def update(self, raw_value: float | None) -> float:
        if raw_value is None:
            return float("nan")
        v = float(raw_value)
        if not np.isfinite(v) or v <= INVALID_SCORE_SENTINEL:
            return float("nan")
        self.history.append(v)
        tail = self.history[-self.window :]
        return float(sum(tail) / len(tail))

    def state_dict(self) -> dict:
        return {"window": self.window, "history": list(self.history)}

    @classmethod
    def from_state_dict(cls, d: dict | None, default_window: int = 2) -> "SelectionSmoother":
        if not d:
            return cls(window=default_window)
        return cls(window=int(d.get("window", default_window)), history=list(d.get("history", [])))


class TopKCheckpointManager:
    """Retain the top-K validation checkpoints (`top_step_<step>.pt`) and prune lower-ranked files."""

    def __init__(self, out_dir: Path, keep_top_k: int = 3, entries: list[dict] | None = None):
        self.out_dir = Path(out_dir)
        self.keep_top_k = max(0, int(keep_top_k))
        self.entries: list[dict] = list(entries or [])

    def _safe_unlink(self, filename: str) -> None:
        name = Path(str(filename)).name
        if not name.startswith("top_step_") or not name.endswith(".pt"):
            return
        root = self.out_dir.resolve()
        p = (self.out_dir / name).resolve()
        if p.parent == root and p.exists():
            p.unlink()

    def record(self, net: TrainableGLACIER, step: int, score: float | None, meta: dict) -> Path | None:
        if self.keep_top_k <= 0 or score is None:
            return None
        sc = float(score)
        if not np.isfinite(sc) or sc <= INVALID_SCORE_SENTINEL:
            return None
        step_i = int(step)
        ranked = sorted(
            [e for e in self.entries if int(e["step"]) != step_i],
            key=lambda e: (float(e["score"]), int(e["step"])),
            reverse=True,
        )
        if len(ranked) >= self.keep_top_k:
            kth = ranked[self.keep_top_k - 1]
            if (sc, step_i) <= (float(kth["score"]), int(kth["step"])):
                return None
        ckpt_path = self.out_dir / f"top_step_{step_i}.pt"
        net.save(ckpt_path, meta)
        ranked.append({"step": step_i, "score": sc, "path": ckpt_path.name})
        ranked.sort(key=lambda e: (float(e["score"]), int(e["step"])), reverse=True)
        dropped = ranked[self.keep_top_k :]
        self.entries = ranked[: self.keep_top_k]
        for d in dropped:
            self._safe_unlink(str(d["path"]))
        C.write_json({"keep_top_k": self.keep_top_k, "checkpoints": self.entries}, self.out_dir / "top_k_checkpoints.json")
        if not any(int(e["step"]) == step_i for e in self.entries):
            return None
        return ckpt_path

    def state_dict(self) -> dict:
        return {"keep_top_k": self.keep_top_k, "entries": list(self.entries)}

    @classmethod
    def from_state_dict(cls, out_dir: Path, d: dict | None, default_k: int = 3) -> "TopKCheckpointManager":
        if not d:
            return cls(out_dir, keep_top_k=default_k)
        return cls(out_dir, keep_top_k=int(d.get("keep_top_k", default_k)), entries=list(d.get("entries", [])))


def spectrum_loss(
    masses: torch.Tensor,
    inten: torch.Tensor,
    valid_pos: torch.Tensor,
    cut_bin: torch.Tensor,
    tgt_bin: torch.Tensor,
    tgt_w: torch.Tensor,
) -> torch.Tensor:
    """One minus smooth matched-peak cosine, completely on `masses.device` in float32.

    Fixes prior train.py bugs:
    - All intermediate tensors created directly on `masses.device` (no CPU hardcoding).
    - Keeps valid_pos positions with `masses > 0` in the scatter even when `inten == 0` at step 0,
      so zero-initialized Arm 2 water-loss gates receive nonzero gradient on step 1.
    - Excludes zero-clamped ghost masses (`masses > 0`) and bins outside `[1, NUM_BINS)`.
    - Uses single-energy 1:1 fast path (no redundant `[B, 150000]` `index_add`).
    """
    device = masses.device
    bins = torch.floor(masses * SCALE).long() + 1
    ok = valid_pos & (masses > 0) & (bins >= 1) & (bins < NUM_BINS)
    bins = torch.where(ok, bins, torch.zeros_like(bins))
    val = torch.where(ok, inten.float(), torch.zeros_like(inten, dtype=torch.float32))
    n_spec = masses.shape[0]
    dense = torch.zeros((n_spec, NUM_BINS), device=device, dtype=torch.float32)
    dense = dense.scatter_reduce(1, bins, val, reduce="amax", include_self=True)
    # Zero out bin 0 (where masked entries were routed) and anything above cut_bin
    bin_idx = torch.arange(NUM_BINS, device=device)[None, :]
    spec = dense * ((bin_idx >= 1) & (bin_idx <= cut_bin[:, None]))
    norm = torch.sqrt(spec.sum(dim=1) + 1e-12)
    s = torch.sqrt(spec + 1e-9) - (1e-9 ** 0.5)
    idx = torch.stack([tgt_bin - 1, tgt_bin, tgt_bin + 1], dim=-1).clamp(0, NUM_BINS - 1)
    matched = torch.gather(s, 1, idx.reshape(n_spec, -1)).reshape(n_spec, -1, 3).amax(dim=-1)
    return 1.0 - (matched * tgt_w).sum(dim=1) / (norm + 1e-6)


def compute_draw_weights(
    df: pd.DataFrame,
    timstof_share: float = 0.35,
    cho_weight: float = 4.0,
    np_weight: float = 1.5,
) -> np.ndarray:
    """Compute per-row sampling probabilities: per-molecule balanced, C,H,O & NP upsampled, enveda-180 capped."""
    _, mol_inv = np.unique(df["molecule_key"].to_numpy(), return_inverse=True)
    per_mol = np.bincount(mol_inv)
    cho = df["cho_only"].to_numpy(dtype=bool)
    libs = df["ingest_lib"].astype(str).to_numpy()
    is_tims = libs == "enveda-180"
    is_np = np.isin(libs, list(NP_LIBS)) & (~is_tims)
    w = np.ones(len(df), dtype=np.float64)
    w *= np.where(cho, cho_weight, 1.0)
    w *= np.where(is_np, np_weight, 1.0)
    w /= per_mol[mol_inv]
    if is_tims.any() and (~is_tims).any():
        w[is_tims] *= timstof_share / w[is_tims].sum()
        w[~is_tims] *= (1.0 - timstof_share) / w[~is_tims].sum()
    return w / w.sum()


def build_size_bucketed_plan(
    row_indices: np.ndarray,
    heavy_atoms: np.ndarray,
    probs: np.ndarray,
    steps: int,
    base_batch: int,
    seed: int,
) -> list[np.ndarray]:
    """Sample training rows according to `probs`, pack into heavy-atom size buckets with adaptive batch sizes, and shuffle batches."""
    rng = np.random.default_rng(seed)
    buckets = bucket_of(heavy_atoms)
    # Estimate expected batch size so we draw enough rows for `steps` batches
    b_probs = np.array([probs[buckets == k].sum() for k in range(len(SIZE_BUCKETS))], dtype=np.float64)
    eff_bs = sum(p * max(2, base_batch // div) for p, (_, div) in zip(b_probs, SIZE_BUCKETS))
    n_draw = int(math.ceil(steps * max(eff_bs, 2.0) * 1.15)) + base_batch * len(SIZE_BUCKETS)
    drawn = rng.choice(len(row_indices), size=n_draw, replace=True, p=probs)
    drawn_buckets = buckets[drawn]
    batches: list[np.ndarray] = []
    for k, (_, div) in enumerate(SIZE_BUCKETS):
        bs = max(2, base_batch // div)
        idx_k = row_indices[drawn[drawn_buckets == k]]
        n_full = len(idx_k) // bs
        for j in range(n_full):
            batches.append(idx_k[j * bs : (j + 1) * bs])
    order = rng.permutation(len(batches))
    batches = [batches[int(i)] for i in order]
    if len(batches) < steps:
        # Top up deterministically if needed (tiny smoke tests)
        extra = [row_indices[rng.choice(len(row_indices), size=min(base_batch, len(row_indices)), replace=True, p=probs)] for _ in range(steps - len(batches))]
        batches.extend(extra)
    return batches[:steps]


def build_eval_batches(row_indices: np.ndarray, heavy_atoms: np.ndarray, base_batch: int) -> list[np.ndarray]:
    """Deterministic size-bucketed batches covering every validation row once."""
    buckets = bucket_of(heavy_atoms)
    batches: list[np.ndarray] = []
    for k, (_, div) in enumerate(SIZE_BUCKETS):
        bs = max(2, base_batch // div)
        sel = row_indices[buckets == k]
        # Sort by heavy_atoms inside bucket for tightest padding
        ord_k = np.argsort(heavy_atoms[buckets == k], kind="stable")
        sel = sel[ord_k]
        for j in range(0, len(sel), bs):
            batches.append(sel[j : j + bs])
    return batches


class SpectrumBatchDataset(torch.utils.data.Dataset):
    """On-the-fly CPU Graphormer featurization with bounded per-worker LRU cache (uint8 edge_input)."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        cut_precursor: bool,
        inten_instruments: tuple[str, ...] = INTEN_INSTRUMENTS,
        cache_max_mols: int = 4000,
        frag_cache_path: Path | None = None,
    ):
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.cut_precursor = bool(cut_precursor)
        self.inten_instruments = tuple(inten_instruments)
        self.cache_max_mols = int(cache_max_mols)
        self.frag_cache_path = Path(frag_cache_path) if frag_cache_path is not None else None
        self._mz = None
        self._it = None
        self._off = None
        self._cache: collections.OrderedDict[str, dict | None] | None = None
        self._frag_cache: dict | None = None

    def _init_worker(self):
        if self._mz is None:
            torch.set_num_threads(1)
            self._mz = np.load(self.table_dir / "peaks_mz.npy", mmap_mode="r")
            self._it = np.load(self.table_dir / "peaks_it.npy", mmap_mode="r")
            self._off = np.load(self.table_dir / "offsets.npy")
            self._cache = collections.OrderedDict()
            if self.frag_cache_path is not None and self.frag_cache_path.exists():
                self._frag_cache = np.load(self.frag_cache_path, allow_pickle=True).item()

    def _feat(self, s: str) -> dict | None:
        assert self._cache is not None
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        try:
            f = features_of(s, compact_edge_input=True)
        except Exception:  # noqa: BLE001
            f = None
        self._cache[s] = f
        if len(self._cache) > self.cache_max_mols:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        self._init_worker()
        rows_in = self.batches[idx]
        feats, en_list, inst_list, kept_rows = [], [], [], []
        cuts, tgt_mzs, tgt_ws = [], [], []
        bitmasks = [] if self._frag_cache is not None else None

        for r in rows_in:
            r = int(r)
            s = str(self.smiles[r])
            f = self._feat(s)
            if f is None:
                continue
            a, b = int(self._off[r]), int(self._off[r + 1])
            pmz = float(self.precursor_mz[r])
            mz = np.asarray(self._mz[a:b], dtype=np.float64)
            it = np.asarray(self._it[a:b], dtype=np.float64)
            if self.cut_precursor:
                cut = min(pmz - C.TERM_BELOW_PRECURSOR, UPPER - 1e-6)
                m = mz <= cut
                mz, it = mz[m], it[m]
            else:
                cut = min(pmz + C.FULL_ABOVE_PRECURSOR, UPPER - 1e-6)
            if len(mz) == 0:
                continue
            w = np.sqrt(np.clip(it, 0.0, None))
            nw = float(np.linalg.norm(w))
            if nw <= 0.0:
                continue
            w = (w / nw).astype(np.float32)

            feats.append(f)
            en_list.append(float(self.energies[r]))
            inst_list.append(str(self.instruments[r]))
            kept_rows.append(r)
            cuts.append(cut)
            tgt_mzs.append(mz)
            tgt_ws.append(w)
            if bitmasks is not None:
                key = (s, round(float(self.energies[r]), 4), C.ROOT_INSTRUMENT_MAP_KEY if hasattr(C, "ROOT_INSTRUMENT_MAP_KEY") else ("QTOF" if str(self.instruments[r]) == "timsTOF" else str(self.instruments[r])))
                bm = self._frag_cache.get(key)
                if bm is None:
                    bitmasks = None
                else:
                    bitmasks.append(bm)

        if not kept_rows:
            return None
        n = len(kept_rows)
        batch = prepare(feats, en_list, ["[M+H]+"] * n, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((n, MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((n, MAX_PEAKS), dtype=torch.float32)
        for j, (mz, w) in enumerate(zip(tgt_mzs, tgt_ws)):
            k = min(len(mz), MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
        cut_bin = torch.tensor([int(math.floor(c * SCALE)) + 1 for c in cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
            "bitmasks": bitmasks,
        }


@torch.no_grad()
def evaluate_validation(
    net: TrainableGLACIER,
    val_loader,
    df_all: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    device: str,
) -> dict:
    """Evaluate strictly on the 2% held-out validation split (loss + exact matched-peak cosines under both peak rules)."""
    net.dropout(False)
    t0 = time.time()
    loss_sum = 0.0
    n_tot = 0
    row_records = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in val_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], device)
            cut_bin = item["cut_bin"].to(device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(device, non_blocking=True)
            tgt_w = item["tgt_w"].to(device, non_blocking=True)
            masses, inten, valid_pos, counts = net.spectrum_rows(batch)
            losses = spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            loss_sum += float(losses.sum().item())
            n_tot += len(losses)

            rows_cpu = item["rows"].tolist()
            counts_cpu = counts.detach().cpu().tolist()
            m_cpu = masses.detach().cpu()
            i_cpu = inten.detach().cpu()
            l_cpu = losses.detach().cpu().tolist()
            for j, r in enumerate(rows_cpu):
                smz, sit = merged(net, m_cpu[j], i_cpu[j], counts_cpu[j])
                a, b = int(offsets[r]), int(offsets[r + 1])
                pmz = float(df_all["precursor_mz"].iat[r])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                # Full cleaned view cosine
                fv = C.full_cleaned_peaks(rmz, rit, pmz)
                cos_full = C.cosine_against_sim(fv[0], fv[1], fv[2], smz, sit) if fv is not None else float("nan")
                # Fragment region (term's rule) cosine
                tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
                cos_term = C.cosine_against_sim(tv[0], tv[1], tv[2], smz, sit) if tv is not None else float("nan")
                row_records.append((
                    str(df_all["molecule_key"].iat[r]),
                    str(df_all["ingest_lib"].iat[r]),
                    str(df_all["instrument_class"].iat[r]),
                    bool(df_all["cho_only"].iat[r]),
                    float(l_cpu[j]),
                    cos_full,
                    cos_term,
                ))
    net.dropout(True)
    if not row_records:
        return {"n_spectra": 0, "n_molecules": 0, "val_loss": float("nan"), "seconds": round(time.time() - t0, 1)}
    vdf = pd.DataFrame(row_records, columns=["molecule_key", "ingest_lib", "instrument_class", "cho_only", "loss", "cos_full", "cos_term"])
    mol_agg = vdf.groupby("molecule_key", as_index=False).agg(
        loss=("loss", "mean"),
        cos_full=("cos_full", "mean"),
        cos_term=("cos_term", "mean"),
        cho_only=("cho_only", "first"),
        is_enveda180=("ingest_lib", lambda x: (x == "enveda-180").any()),
    )
    out = {
        "n_spectra": int(n_tot),
        "n_molecules": int(len(mol_agg)),
        "val_loss_spec": round(loss_sum / max(n_tot, 1), 6),
        "val_loss_mol": round(float(mol_agg["loss"].mean()), 6),
        "cos_full_mol": round(float(mol_agg["cos_full"].mean()), 6),
        "cos_term_mol": round(float(mol_agg["cos_term"].mean()), 6),
        "enveda180_cos_full": round(float(mol_agg.loc[mol_agg["is_enveda180"], "cos_full"].mean()), 6)
        if mol_agg["is_enveda180"].any()
        else None,
        "enveda180_cos_term": round(float(mol_agg.loc[mol_agg["is_enveda180"], "cos_term"].mean()), 6)
        if mol_agg["is_enveda180"].any()
        else None,
        "cho_cos_full": round(float(mol_agg.loc[mol_agg["cho_only"], "cos_full"].mean()), 6)
        if mol_agg["cho_only"].any()
        else None,
        "cho_cos_term": round(float(mol_agg.loc[mol_agg["cho_only"], "cos_term"].mean()), 6)
        if mol_agg["cho_only"].any()
        else None,
        "other_cos_term": round(float(mol_agg.loc[~mol_agg["is_enveda180"], "cos_term"].mean()), 6)
        if (~mol_agg["is_enveda180"]).any()
        else None,
        "seconds": round(time.time() - t0, 1),
    }
    return out


def make_optimizer(net: TrainableGLACIER, lr: float, encoder_lr: float, gate_lr: float, weight_decay: float):
    """Build AdamW with mild weight decay (0 on biases/norms/gate) and separate LRs for gate and optional own encoder."""
    params = net.trainable(encoder=True)
    decay_rest, nodecay_rest = [], []
    decay_enc, nodecay_enc = [], []
    gate_params = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name in GATE_PARAM_NAMES:
            gate_params.append(p)
        elif name.startswith("inten_root_module."):
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                nodecay_enc.append(p)
            else:
                decay_enc.append(p)
        else:
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                nodecay_rest.append(p)
            else:
                decay_rest.append(p)
    groups = []
    if decay_rest:
        groups.append({"params": decay_rest, "lr": lr, "weight_decay": weight_decay})
    if nodecay_rest:
        groups.append({"params": nodecay_rest, "lr": lr, "weight_decay": 0.0})
    if gate_params:
        groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0})
    if decay_enc:
        groups.append({"params": decay_enc, "lr": encoder_lr, "weight_decay": weight_decay})
    if nodecay_enc:
        groups.append({"params": nodecay_enc, "lr": encoder_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups), params


def lr_scale(step: int, warmup: int, total_steps: int, min_lr_ratio: float = 0.01) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio` (default 0.01)."""
    floor = float(min_lr_ratio)
    if not (0.0 <= floor <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    s = max(0, int(step))
    w = max(0, int(warmup))
    if w > 0 and s <= w:
        return s / float(w)
    denom = max(1, int(total_steps) - w)
    prog = min(1.0, max(0.0, (s - w) / float(denom)))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def run_profile(net: TrainableGLACIER, loader, device: str, warmup_steps: int, timed_steps: int, lr: float, weight_decay: float) -> dict:
    """Stage 0 GPU timing & profiling trial: separates DataLoader, root/decoder, _dag.unique_rows sync, and inten+backward."""
    opt, params = make_optimizer(net, lr=lr, encoder_lr=lr * 0.3, gate_lr=5e-3, weight_decay=weight_decay)
    net.dropout(True)
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()

    def sync():
        if is_cuda:
            torch.cuda.synchronize()

    timers = {"data_wait": 0.0, "to_device": 0.0, "root_and_frag_decode": 0.0, "dag_unique_rows": 0.0, "inten_fwd_loss": 0.0, "backward_step": 0.0}
    total_spectra = 0
    max_atoms_seen = 0
    step_times = []

    it = iter(loader)
    for step in range(warmup_steps + timed_steps):
        t_data0 = time.perf_counter()
        try:
            item = next(it)
        except StopIteration:
            break
        t_data1 = time.perf_counter()
        if item is None:
            continue
        timed = step >= warmup_steps

        t0 = time.perf_counter()
        batch = to_device(item["batch"], device)
        cut_bin = item["cut_bin"].to(device, non_blocking=True)
        tgt_bin = item["tgt_bin"].to(device, non_blocking=True)
        tgt_w = item["tgt_w"].to(device, non_blocking=True)
        sync()
        t1 = time.perf_counter()

        with torch.no_grad():
            root_tokens, nodes = net._embed(batch, net.root_module, append_is_timstof=False)
            predicted = net.breakpoint_forward(nodes, root_tokens, batch["num_atoms"], batch["root_form_vecs"], last_only=True)
            breakpoints = net.breakpoint_inference(
                predicted["frag_logits"][-1], predicted["frag_card_logits"][-1], batch["num_atoms"]
            )
        sync()
        t2 = time.perf_counter()

        with torch.no_grad():
            from pipeline.glacier import _nn as nn_utils
            fragments, counts = net.breakpoints_to_patterns(breakpoints, batch["adj_matrices"], batch["num_atoms"])
            prop = {
                "root_tokens": root_tokens,
                "nodes": nodes,
                "fragments": nn_utils.pack_padded_tensor(fragments, counts).bool(),
                "counts": counts,
            }
        sync()
        t3 = time.perf_counter()

        masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
        loss = spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w).mean()
        sync()
        t4 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sync()
        t5 = time.perf_counter()

        if timed:
            timers["data_wait"] += t_data1 - t_data0
            timers["to_device"] += t1 - t0
            timers["root_and_frag_decode"] += t2 - t1
            timers["dag_unique_rows"] += t3 - t2
            timers["inten_fwd_loss"] += t4 - t3
            timers["backward_step"] += t5 - t4
            step_times.append((t_data1 - t_data0) + (t5 - t0))
            total_spectra += int(batch["num_atoms"].shape[0])
            max_atoms_seen = max(max_atoms_seen, int(batch["num_atoms"].max().item()))

    n_done = len(step_times)
    total_s = sum(step_times)
    dag_share = timers["dag_unique_rows"] / total_s if total_s > 0 else 0.0
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"
    peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if is_cuda else 0.0
    res = {
        "device": device,
        "gpu_name": gpu_name,
        "timed_steps": n_done,
        "total_spectra": total_spectra,
        "max_heavy_atoms_seen": max_atoms_seen,
        "seconds_total": round(total_s, 3),
        "seconds_per_step_mean": round(total_s / max(n_done, 1), 4),
        "seconds_per_step_median": round(float(np.median(step_times)), 4) if step_times else 0.0,
        "spectra_per_second": round(total_spectra / max(total_s, 1e-6), 2),
        "peak_vram_mb": peak_mem_mb,
        "breakdown_seconds_per_step": {k: round(v / max(n_done, 1), 4) for k, v in timers.items()},
        "breakdown_share": {k: round(v / max(total_s, 1e-9), 4) for k, v in timers.items()},
        "dag_unique_rows_share": round(dag_share, 4),
        "recommend_frag_cache": bool(dag_share > 0.15),
    }
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--out-root", default=str(C.STAGE1_DIR))
    ap.add_argument("--release-ckpt", default=str(C.GLACIER_CKPT))
    ap.add_argument("--init", default=None, help="initialize from a TrainableGLACIER checkpoint")
    ap.add_argument("--resume", default=None, help="resume from a run directory containing train_state.pt")
    ap.add_argument("--losses", nargs="*", default=[])
    ap.add_argument("--own-encoder", action="store_true")
    ap.add_argument("--gate-type", choices=VALID_GATE_TYPES, default="tanh", help="neutral-loss gate activation ('tanh' or non-saturating 'softplus')")
    ap.add_argument("--cut-precursor", action="store_true", help="cut target at <= precursor - 1.5 Da (Stage 0 decision)")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--stop-step", type=int, default=0, help="optional early stop step (0 = run to --steps; preserves LR schedule over --steps)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder-lr", type=float, default=3e-5)
    ap.add_argument("--gate-lr", type=float, default=5e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01, help="cosine LR decay floor as fraction of base LR")
    ap.add_argument("--scale-microbatch-loss", action="store_true", default=True, help="scale microbatch loss by len(batch)/batch to eliminate size-bucket distortion")
    ap.add_argument("--no-scale-microbatch-loss", dest="scale_microbatch_loss", action="store_false")
    ap.add_argument("--selection-smooth-window", type=int, default=2, help="rolling-mean eval window for checkpoint selection (1 = raw)")
    ap.add_argument("--keep-top-k", type=int, default=3, help="retain top-K validation checkpoints on disk (0 = disabled)")
    ap.add_argument("--timstof-share", type=float, default=0.35)
    ap.add_argument("--cho-weight", type=float, default=4.0)
    ap.add_argument("--np-weight", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=0, help="optional cap on validation rows (0 = full 2% val split)")
    ap.add_argument("--frag-cache", default=None, help="optional path to cached fragment bitmask dict (.npy)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", action="store_true", help="run Stage 0 timing & profiling trial only")
    ap.add_argument("--profile-warmup", type=int, default=10)
    ap.add_argument("--profile-steps", type=int, default=40)
    args = ap.parse_args()

    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    table_dir = Path(args.table)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)

    with lock(out):
        C.write_json(vars(args), out / "config.json")
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        # Require >=1 peak under the active target rule
        peak_col = "n_peaks_frag" if args.cut_precursor else "n_peaks_full"
        valid_rows = (df[peak_col] > 0).to_numpy()
        train_mask = (df["split"] == "train").to_numpy() & valid_rows
        val_mask = (df["split"] == "val").to_numpy() & valid_rows
        train_idx = np.flatnonzero(train_mask)
        val_idx = np.flatnonzero(val_mask)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = compute_draw_weights(train_df, args.timstof_share, args.cho_weight, args.np_weight)
        n_plan_steps = (args.profile_warmup + args.profile_steps + 5) if args.profile else args.steps
        train_batches = build_size_bucketed_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, n_plan_steps, args.batch, args.seed
        )
        val_batches = build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.batch)

        bucket_weights = effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), args.batch, SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )
        C.log(
            f"{args.name}: device={args.device}, train_rows={len(train_idx):,} ({train_df['molecule_key'].nunique():,} mols), "
            f"val_rows={len(val_idx):,} ({df.iloc[val_idx]['molecule_key'].nunique():,} mols), "
            f"enveda180_draw_share={probs[train_df['ingest_lib'] == 'enveda-180'].sum():.3f}, "
            f"cho_draw_share={probs[train_df['cho_only']].sum():.3f}, cut_precursor={args.cut_precursor}, "
            f"scale_mb={args.scale_microbatch_loss}, min_lr_ratio={args.min_lr_ratio}"
        )
        C.log(f"Effective size-bucket weights: {json.dumps(bucket_weights)}")

        # Model initialization or resume
        start_step = 0
        best_val_metric = -1e9
        resume_state = None
        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            net = TrainableGLACIER.load(resume_state["model_path"], device=args.device)
            start_step = int(resume_state["step"])
            best_val_metric = float(resume_state["best_val_metric"])
            C.log(f"Resumed {args.name} from step {start_step} (best_val={best_val_metric:.6f})")
        elif args.init:
            net = TrainableGLACIER.load(args.init, device=args.device)
        else:
            net = TrainableGLACIER.from_release(
                args.release_ckpt,
                losses=args.losses,
                own_encoder=args.own_encoder,
                inten_instruments=INTEN_INSTRUMENTS,
                gate_type=args.gate_type,
            ).to(args.device)

        sm_arr = df["glacier_smiles"].to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        cho_arr = df["cho_only"].to_numpy(dtype=bool)
        frag_cache = Path(args.frag_cache) if args.frag_cache else None

        if args.profile:
            ds = SpectrumBatchDataset(
                table_dir, train_batches, sm_arr, inst_arr, en_arr, pmz_arr, args.cut_precursor,
                net.inten_instruments, frag_cache_path=frag_cache,
            )
            loader = torch.utils.data.DataLoader(
                ds, batch_size=None, shuffle=False, num_workers=args.workers,
                prefetch_factor=2 if args.workers else None, persistent_workers=bool(args.workers),
            )
            prof = run_profile(net, loader, args.device, args.profile_warmup, args.profile_steps, args.lr, args.weight_decay)
            C.write_json(prof, out / "profile.json")
            C.log(f"Profile result: {json.dumps(prof, indent=2)}")
            return

        # Full Stage 1 training loop
        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        remaining_batches = train_batches[start_step:stop_target]
        train_ds = SpectrumBatchDataset(
            table_dir, remaining_batches, sm_arr, inst_arr, en_arr, pmz_arr, args.cut_precursor,
            net.inten_instruments, frag_cache_path=frag_cache,
        )
        val_ds = SpectrumBatchDataset(
            table_dir, val_batches, sm_arr, inst_arr, en_arr, pmz_arr, args.cut_precursor,
            net.inten_instruments, frag_cache_path=frag_cache,
        )
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=4 if args.workers else None, persistent_workers=bool(args.workers),
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=2 if args.workers else None, persistent_workers=False,
        )

        opt, params = make_optimizer(net, args.lr, args.encoder_lr, args.gate_lr, args.weight_decay)
        base_lrs = [g["lr"] for g in opt.param_groups]
        if resume_state is not None:
            opt.load_state_dict(resume_state["optimizer_state"])
            # Move optimizer moment tensors to active device while keeping AdamW `step` counters on CPU
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        st[k] = v.to(args.device)

        C.log(
            f"Trainable params: {sum(p.numel() for p in params):,} | losses={list(net.losses)} | "
            f"own_encoder={net.own_encoder} | inten_instruments={list(net.inten_instruments)}"
        )
        net.dropout(True)
        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        smoother = SelectionSmoother.from_state_dict(
            resume_state.get("selection_smoother") if resume_state else None,
            default_window=args.selection_smooth_window,
        )
        top_k_mgr = TopKCheckpointManager.from_state_dict(
            out,
            resume_state.get("top_k_manager") if resume_state else None,
            default_k=args.keep_top_k,
        )

        # Step 0 baseline validation reading (only on fresh run)
        if start_step == 0:
            vres = evaluate_validation(net, val_loader, df, peaks_mz, peaks_it, offsets, args.device)
            best_val_metric = float(vres["cos_term_mol"]) if np.isfinite(vres.get("cos_term_mol", float("nan"))) else -1e9
            C.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": vars(args)}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)

        run_loss, run_cho, n_all, n_cho = 0.0, 0.0, 0, 0
        t_last = time.time()

        for offset_step, item in enumerate(train_loader, start=1):
            step = start_step + offset_step
            if item is None:
                continue
            sc = lr_scale(step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            batch = to_device(item["batch"], args.device)
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)
            pre_frags = None
            if item.get("bitmasks") is not None:
                pre_frags = unpack_fragments_bitmask(item["bitmasks"], batch["num_atoms"], args.device)

            masses, inten, valid_pos, _ = net.spectrum_rows(batch, precomputed_fragments=pre_frags)
            losses = spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            mb_scale = microbatch_loss_scale(len(losses), args.batch, grad_accum=1, enabled=args.scale_microbatch_loss)
            loss = losses.mean() * mb_scale

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            net.clamp_gates_()

            with torch.no_grad():
                l_cpu = losses.detach().cpu().numpy()
                r_cpu = item["rows"].numpy()
                is_cho = cho_arr[r_cpu]
                run_loss += float(l_cpu.sum())
                n_all += len(l_cpu)
                if is_cho.any():
                    run_cho += float(l_cpu[is_cho].sum())
                    n_cho += int(is_cho.sum())

            if step % args.log_every == 0 or step == args.steps:
                el = time.time() - t_last
                gate_vals = net.ext_gate_values()
                rec = {
                    "step": step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / max(1, args.log_every), 4),
                    "lr": round(opt.param_groups[0]["lr"], 8),
                    "train_loss": round(run_loss / max(n_all, 1), 6),
                    "train_loss_cho": round(run_cho / max(n_cho, 1), 6) if n_cho else None,
                    "ext_gate": gate_vals,
                }
                C.log(
                    f"step {step}/{args.steps}: loss={rec['train_loss']:.4f} "
                    f"(cho={rec['train_loss_cho'] if rec['train_loss_cho'] is not None else 'n/a'}) "
                    f"lr={rec['lr']:.2e} {rec['sec_per_step']:.3f}s/step gate={gate_vals}"
                )
                write_log(rec)
                run_loss, run_cho, n_all, n_cho = 0.0, 0.0, 0, 0
                t_last = time.time()

            if step % args.eval_every == 0 or step == args.steps or step == stop_target:
                vres = evaluate_validation(net, val_loader, df, peaks_mz, peaks_it, offsets, args.device)
                raw_metric = float(vres.get("cos_term_mol", float("nan")))
                val_metric = smoother.update(raw_metric)
                vres["selection_score_raw"] = round(raw_metric, 6) if np.isfinite(raw_metric) and raw_metric > INVALID_SCORE_SENTINEL else None
                vres["selection_score_smooth"] = round(val_metric, 6) if np.isfinite(val_metric) else None
                is_best = bool(np.isfinite(val_metric) and val_metric > best_val_metric)
                if is_best:
                    best_val_metric = val_metric
                meta_s = {"step": step, "val": vres, "config": vars(args)}
                step_ckpt = out / f"step_{step}.pt"
                net.save(step_ckpt, meta_s)
                net.save(out / "last.pt", meta_s)
                if is_best:
                    net.save(out / "best.pt", meta_s)
                top_k_mgr.record(net, step, val_metric, meta_s)
                torch.save(
                    {
                        "step": step,
                        "model_path": str(out / "last.pt"),
                        "best_val_metric": best_val_metric,
                        "selection_smoother": smoother.state_dict(),
                        "top_k_manager": top_k_mgr.state_dict(),
                        "optimizer_state": opt.state_dict(),
                    },
                    out / "train_state.pt",
                )
                C.log(f"step {step} VAL (best={is_best}, smooth={val_metric:.6f}): {json.dumps(vres)}")
                write_log({"step": step, "seconds": round(time.time() - t0, 1), "val": vres, "is_best": is_best})
                t_last = time.time()

        C.log(f"Training finished in {(time.time() - t0) / 60:.1f} min | best_val_cos_term={best_val_metric:.6f}")


if __name__ == "__main__":
    main()
