"""Two-level AnaCross scoring of evaluation jobs (torch and numpy only: runs on Colab without RDKit or the reference).

A scoring bundle holds the four stores of `train.Stores` (query spectra, relative spectra, relatives, candidate rows),
the units (query spectrum, candidate row) and the slate jobs (up to K unit ids, all of one query spectrum).

  level 1  per unit: the real and blind candidate vectors (model.cand_vectors; they depend only on the spectrum and
           the candidate's own relatives), computed once and reused by every slate holding the unit;
  level 2  per slate job: the comparative slate transformer on the stacked vectors, real and blind logits, and
           z = real - blind zero-meaned over the slate (exactly 0 for a query spectrum without peaks).

`score_bundle(..., no_peaks=True)` is the P3 blind control (every query peak removed): z is exactly 0 everywhere.
Bundles are .npz files of numeric arrays only (allow_pickle=False).

`ensemble_z` averages several checkpoints' job z values. AGENTS.md: when the checkpoints' score spreads differ by more
than 1.25x (max std / min std over the finite real-job entries), each checkpoint is first rescaled by mean_std /
its_std. Scaling keeps every slate's zero mean, the NaN padding and an exact-zero blind control.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from pipeline.orth_anacross.model import AnaCross, AnaCrossConfig
from pipeline.orth_anacross.train import Stores, make_batch, to_device

STORE_PREFIX = {"q": "q__", "rspec": "rs__", "rel": "rel__", "cand": "cand__"}


def save_bundle(path: str | Path, st: Stores, unit_q: np.ndarray, unit_c: np.ndarray, job_units: np.ndarray,
                extra: Mapping[str, np.ndarray] | None = None) -> Path:
    arrs: dict[str, np.ndarray] = {}
    for name, pre in STORE_PREFIX.items():
        for k, v in getattr(st, name).items():
            arrs[pre + k] = np.asarray(v)
    arrs.update({"unit_q": np.asarray(unit_q, np.int64), "unit_c": np.asarray(unit_c, np.int64),
                 "job_units": np.asarray(job_units, np.int64)})
    for k, v in (extra or {}).items():
        arrs["x__" + k] = np.asarray(v)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrs)
    return path


def _hash_array(h, tag: str, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(np.asarray(arr))
    h.update(f"|{tag}|{a.dtype.str}|{a.shape!r}|".encode())
    h.update(a.tobytes())


def bundle_digest(population: str, n_real_jobs: int, unit_q: np.ndarray, unit_c: np.ndarray,
                  job_units: np.ndarray, stores: Stores, recon_digest: str = "") -> str:
    """SHA-256 identity binding a scoring bundle's population, real-job count, unit/job layout, ALL four scored
    stores (q, rspec, rel, cand: name, dtype, shape and bytes in sorted key order), and any reconstruction
    identity/order digest (`recon_digest`). Saved z values carry it so they can only be loaded against the exact
    bundle and mapping that produced them."""
    import hashlib

    h = hashlib.sha256()
    h.update(f"orth_anacross_bundle/v2|{population}|{int(n_real_jobs)}|{recon_digest}".encode())
    for tag, a in (("unit_q", unit_q), ("unit_c", unit_c), ("job_units", job_units)):
        _hash_array(h, tag, np.asarray(a, np.int64))
    for name in ("q", "rspec", "rel", "cand"):
        store = getattr(stores, name)
        for k in sorted(store):
            _hash_array(h, f"{name}.{k}", store[k])
    return h.hexdigest()


def bundle_identity(path: str | Path) -> dict[str, Any]:
    """{population, bundle_digest, n_real_jobs, job_units, recon_digest} of a saved bundle, its stored digest checked
    against the layout arrays, all four scored stores, and any stored reconstruction digest. Raises ValueError for a
    bundle without an identity or any content/mapping mismatch."""
    st, uq, uc, ju, extra = load_bundle(path)
    if "bundle_digest" not in extra or "population" not in extra or "n_real_jobs" not in extra:
        raise ValueError(f"{path}: a bundle without population / bundle_digest; prepare it again")
    pop = str(extra["population"][0])
    nr = int(extra["n_real_jobs"][0])
    stored = str(extra["bundle_digest"][0])
    recon = str(extra["recon_digest"][0]) if "recon_digest" in extra else ""
    got = bundle_digest(pop, nr, uq, uc, ju, st, recon_digest=recon)
    if got != stored:
        raise ValueError(f"{path}: bundle_digest {stored[:12]}... does not match its arrays ({got[:12]}...)")
    return {"population": pop, "bundle_digest": stored, "n_real_jobs": nr, "job_units": ju, "recon_digest": recon}


def load_bundle(path: str | Path) -> tuple[Stores, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=False)
        d = {k: z[k] for k in z.files}
    st = Stores(*({k[len(pre):]: v for k, v in d.items() if k.startswith(pre)} for pre in STORE_PREFIX.values()))
    extra = {k[3:]: v for k, v in d.items() if k.startswith("x__")}
    return st, d["unit_q"], d["unit_c"], d["job_units"], extra


def load_model(ckpt: str | Path, device: torch.device) -> AnaCross:
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = AnaCross(AnaCrossConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def amp_dtype(device: torch.device) -> torch.dtype:
    """bfloat16 where the GPU supports it (L4, A100, H100), else float16 (T4)."""
    return torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16


class _EntryBatches(torch.utils.data.Dataset):
    """Batch i = the collated entries of batch i (query spectrum, up to `chunk` candidate rows each)."""

    def __init__(self, st: Stores, entries: list[tuple[int, np.ndarray]], unit_c: np.ndarray, per: int,
                 no_peaks: bool) -> None:
        self.st, self.entries, self.unit_c, self.per, self.no_peaks = st, entries, unit_c, per, no_peaks

    def __len__(self) -> int:
        return math.ceil(len(self.entries) / self.per)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ch = self.entries[i * self.per:(i + 1) * self.per]
        return make_batch(self.st, [(q, self.unit_c[u].tolist()) for q, u in ch], k_pad=max(len(u) for _, u in ch),
                          no_peaks=self.no_peaks, xset=False)


def _entries(unit_q: np.ndarray, chunk: int) -> list[tuple[int, np.ndarray]]:
    n = len(unit_q)
    order = np.lexsort((np.arange(n), unit_q))
    out: list[tuple[int, np.ndarray]] = []
    a = 0
    while a < n:
        q = unit_q[order[a]]
        b = a
        while b < n and unit_q[order[b]] == q and b - a < chunk:
            b += 1
        out.append((int(q), order[a:b]))
        a = b
    return out


@torch.no_grad()
def unit_vectors(model: AnaCross, st: Stores, unit_q: np.ndarray, unit_c: np.ndarray, device: torch.device, *,
                 chunk: int = 16, batch_units: int = 512, no_peaks: bool = False, amp: Any = None, workers: int = 0,
                 log=print) -> tuple[torch.Tensor, torch.Tensor]:
    """Real and blind candidate vectors [n_units, d] (on `device`). Units are grouped by query spectrum into entries
    of up to `chunk` candidates; about `batch_units` units per forward pass; `workers` collation processes."""
    n = len(unit_q)
    d = model.cfg.d
    dt = amp_dtype(device) if device.type == "cuda" else torch.float32
    real = torch.zeros(n, d, device=device, dtype=dt)
    blind = torch.zeros(n, d, device=device, dtype=dt)
    amp = amp or torch.autocast("cpu", enabled=False)
    entries = _entries(unit_q, chunk)
    per = max(1, batch_units // chunk)
    ds = _EntryBatches(st, entries, unit_c, per, no_peaks)
    it = (torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=4)
          if workers else (ds[i] for i in range(len(ds))))
    t0 = time.time()
    for i, bt in enumerate(it):
        ch = entries[i * per:(i + 1) * per]
        bt = to_device(bt, device)
        with amp:
            cr, cb = model.cand_vectors(bt, "q")
        pos = bt["pos"]
        for j, (_, u) in enumerate(ch):
            p = pos[j, :len(u)]
            uu = torch.as_tensor(u, device=device)
            real[uu] = cr[j, p].to(dt)
            blind[uu] = cb[j, p].to(dt)
        if i % 200 == 0 or i == len(ds) - 1:
            log(f"  unit vectors: batch {i + 1}/{len(ds)} ({time.time() - t0:.0f} s)")
    return real, blind


@torch.no_grad()
def slate_z(model: AnaCross, real_v: torch.Tensor, blind_v: torch.Tensor, has_peaks_unit: torch.Tensor,
            job_units: np.ndarray, device: torch.device, *, batch: int = 4096, amp: Any = None) -> np.ndarray:
    """z [n_jobs, K] (nan at padding) of every slate job (unit ids, -1 padded)."""
    amp = amp or torch.autocast("cpu", enabled=False)
    n, K = job_units.shape
    out = np.full((n, K), np.nan, np.float32)
    ju = torch.as_tensor(job_units, device=device)
    for a in range(0, n, batch):
        u = ju[a:a + batch]
        cm = u >= 0
        u0 = u.clamp(min=0)
        with amp:
            r = model.slate_logits(real_v[u0], cm)
            bl = model.slate_logits(blind_v[u0], cm)
        hp = has_peaks_unit[u0[:, 0]]
        z = model.comparative(r.float(), bl.float(), hp, cm)
        z = torch.where(cm, z, torch.full_like(z, float("nan")))
        out[a:a + batch] = z.cpu().numpy()
    return out


def score_bundle(model: AnaCross, st: Stores, unit_q: np.ndarray, unit_c: np.ndarray, job_units: np.ndarray,
                 device: torch.device, *, no_peaks: bool = False, chunk: int = 16, batch_units: int = 512,
                 workers: int = 0, log=print) -> np.ndarray:
    amp = torch.autocast("cuda", dtype=amp_dtype(device)) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    rv, bv = unit_vectors(model, st, unit_q, unit_c, device, chunk=chunk, batch_units=batch_units, no_peaks=no_peaks,
                          amp=amp, workers=workers, log=log)
    pp = st.q["peak_ptr"]
    has_q = (np.diff(pp) > 0) & (not no_peaks)
    hp = torch.as_tensor(has_q[unit_q], device=device)
    return slate_z(model, rv, bv, hp, job_units, device, amp=amp)


def blind_check(model: AnaCross, st: Stores, unit_q: np.ndarray, unit_c: np.ndarray, job_units: np.ndarray,
                device: torch.device, n_jobs: int = 256) -> float:
    """max |z| of the first n_jobs slate jobs with every query peak removed (P3 blind: exactly 0)."""
    sel = job_units[:n_jobs]
    used = np.unique(sel[sel >= 0])
    remap = np.full(len(unit_q), -1, np.int64)
    remap[used] = np.arange(len(used))
    z = score_bundle(model, st, unit_q[used], unit_c[used], np.where(sel >= 0, remap[np.maximum(sel, 0)], -1), device,
                     no_peaks=True, log=lambda *_: None)
    v = z[np.isfinite(z)]
    return float(np.max(np.abs(v))) if len(v) else 0.0


SPREAD_RATIO_MAX = 1.25
SPREAD_STD_MIN = 1e-12


def ensemble_z(z_list: list[np.ndarray], n_real_jobs: int | None = None,
               z_blind_list: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """(mean z, mean blind z, info) of checkpoints' job z arrays (same shape and padding). The spread of a
    checkpoint is the std of its finite entries among the first `n_real_jobs` jobs (all jobs when None). With >= 2
    checkpoints of positive spread whose max / min spread exceeds SPREAD_RATIO_MAX, checkpoint k is multiplied by
    mean_spread / spread_k before averaging (a checkpoint of zero spread keeps factor 1). info: ckpt_stds, spread_ratio,
    calibrated, scales."""
    if not z_list:
        raise ValueError("ensemble_z: no z arrays")
    shapes = {tuple(np.shape(z)) for z in z_list}
    if len(shapes) != 1:
        raise ValueError(f"ensemble_z: z arrays differ in shape {sorted(shapes)}")
    nr = len(z_list[0]) if n_real_jobs is None else int(n_real_jobs)
    stds = []
    for z in z_list:
        v = np.asarray(z[:nr], np.float64)
        v = v[np.isfinite(v)]
        stds.append(float(np.std(v)) if len(v) else 0.0)
    pos = [x for x in stds if x > SPREAD_STD_MIN]
    ratio = (max(pos) / min(pos)) if len(pos) >= 2 else 1.0
    calibrated = len(pos) >= 2 and ratio > SPREAD_RATIO_MAX
    mean_std = float(np.mean(pos)) if pos else 0.0
    scales = [(mean_std / x if (calibrated and x > SPREAD_STD_MIN) else 1.0) for x in stds]
    k = len(z_list)
    z = sum(np.asarray(zz, np.float64) * f for zz, f in zip(z_list, scales)) / k
    zb = None
    if z_blind_list is not None:
        if len(z_blind_list) != k:
            raise ValueError("ensemble_z: one blind array per checkpoint")
        zb = sum(np.asarray(b, np.float64) * f for b, f in zip(z_blind_list, scales)) / k
        zb = zb.astype(np.float32)
    info = {"n_checkpoints": k, "ckpt_stds": stds, "spread_ratio": float(ratio), "calibrated": bool(calibrated),
            "scales": [float(x) for x in scales], "spread_ratio_max": SPREAD_RATIO_MAX, "n_real_jobs": nr}
    return z.astype(np.float32), zb, info


def ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))
